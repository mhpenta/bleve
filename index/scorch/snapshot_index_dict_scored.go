//  Copyright (c) 2026 Couchbase, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// 		http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package scorch

import (
	"context"
	"fmt"
	"reflect"
	"sync/atomic"

	"github.com/RoaringBitmap/roaring/v2"
	"github.com/blevesearch/bleve/v2/search"
	"github.com/blevesearch/bleve/v2/size"
	index "github.com/blevesearch/bleve_index_api"
	segment "github.com/blevesearch/scorch_segment_api/v2"
)

// OptimizeScoredDisjunction enables IndexSnapshotFieldDict.ScoredTermsReader,
// which drives scored multi-term disjunctions (such as numeric/date ranges)
// from a cached per-segment union bitmap and lazily opens postings iterators
// only for the (segment, term) pairs that actually match a visited document.
var OptimizeScoredDisjunction = true

var reflectStaticSizeScoredTermSetReader int

func init() {
	var r scoredTermSetReader
	reflectStaticSizeScoredTermSetReader = int(reflect.TypeOf(r).Size())
}

// scoredSegTerm records one term that has at least one live document in a
// segment, together with its deletion-masked membership set. Immutable once
// stored in a scoredRangeEntry.
type scoredSegTerm struct {
	termIdx   int
	term      []byte
	postings  *roaring.Bitmap // nil when singleDoc holds the sole live doc
	singleDoc uint32
}

func (s *scoredSegTerm) contains(localDoc uint32) bool {
	if s.postings != nil {
		return s.postings.Contains(localDoc)
	}
	return s.singleDoc == localDoc
}

// scoredRangeEntry is an immutable cached summary for a set of terms in one
// field on one IndexSnapshot. Every bitmap inside it is deletion-masked and
// read-only so concurrent searches can share it safely.
type scoredRangeEntry struct {
	unionBitmaps []*roaring.Bitmap // per segment; nil if segment has no matches
	termCounts   []uint64          // live doc count per term across all segments
	segTerms     [][]scoredSegTerm // per segment; non-empty terms in ascending termIdx order
	segDisjoint  []bool            // per segment; true if each doc matches at most one term
	allDisjoint  bool              // true if every segment is disjoint
	bytesRead    uint64            // bytes read building the bitmaps
}

// ScoredTermsReader returns a ScoredTermSetReader over the documents containing
// any of terms in this dictionary's field, preserving exact per-term counts,
// frequencies, norms, and optional term vectors.
//
// It returns nil, nil when the optimization does not apply (disabled, fewer
// than two terms, dictionary not opened for random lookup, updated field index,
// or a segment does not support OrInto).
func (i *IndexSnapshotFieldDict) ScoredTermsReader(ctx context.Context,
	terms [][]byte, includeTermVectors bool) (search.ScoredTermSetReader, error) {
	if !OptimizeScoredDisjunction || i.snapshot == nil || len(terms) <= 1 ||
		len(i.cursors) != len(i.snapshot.segment) {
		return nil, nil
	}
	if info, ok := i.snapshot.updatedFields[i.field]; ok && (info.Index || info.Deleted) {
		return nil, nil
	}
	bySegment := make([]segment.TermDictionary, len(i.snapshot.segment))
	for _, c := range i.cursors {
		if c.dict == nil || c.segIdx < 0 || c.segIdx >= len(bySegment) ||
			bySegment[c.segIdx] != nil {
			return nil, nil
		}
		bySegment[c.segIdx] = c.dict
	}

	key := lookupCacheKey(nil, 's', i.field, terms)
	var entry *scoredRangeEntry
	if v, ok := i.snapshot.lookups.get(key); ok {
		entry = v.(*scoredRangeEntry)
	} else {
		var err error
		entry, err = i.buildScoredRangeEntry(bySegment, terms)
		if err != nil || entry == nil {
			return nil, err
		}
		i.snapshot.lookups.put(key, entry, entry.cacheSize())
	}

	i.reportUnadornedTermsRead(ctx, entry.bytesRead)

	nSegs := len(bySegment)
	return &scoredTermSetReader{
		snapshot:           i.snapshot,
		entry:              entry,
		dicts:              bySegment,
		includeTermVectors: includeTermVectors,
		ctx:                ctx,
		unionItrs:          make([]roaring.IntPeekable, nSegs),
		lastPos:            make([]int, nSegs),
		segItrs:            make([][]segment.PostingsIterator, nSegs),
	}, nil
}

func (i *IndexSnapshotFieldDict) buildScoredRangeEntry(
	bySegment []segment.TermDictionary, terms [][]byte) (*scoredRangeEntry, error) {
	nSegs := len(bySegment)
	unionBitmaps := make([]*roaring.Bitmap, nSegs)
	termCounts := make([]uint64, len(terms))
	segTerms := make([][]scoredSegTerm, nSegs)
	segDisjoint := make([]bool, nSegs)
	allDisjoint := true
	var bytesRead uint64
	var tmpBM *roaring.Bitmap

	for segIdx, dict := range bySegment {
		deleted := i.snapshot.segment[segIdx].deleted
		var pl segment.PostingsList
		var unionBM *roaring.Bitmap
		var sharedUnion bool
		var sumCard uint64
		var sts []scoredSegTerm

		for termIdx, term := range terms {
			var err error
			pl, err = dict.PostingsList(term, deleted, pl)
			if err != nil {
				return nil, err
			}
			bytesRead += pl.BytesRead()
			o, ok := pl.(postingsListOrInto)
			if !ok {
				return nil, nil
			}
			cnt := pl.Count()
			if cnt == 0 {
				continue
			}
			termCounts[termIdx] += cnt
			sumCard += cnt

			termCopy := append([]byte(nil), term...)
			if cnt == 1 {
				if tmpBM == nil {
					tmpBM = roaring.New()
				} else {
					tmpBM.Clear()
				}
				o.OrInto(tmpBM)
				if deleted != nil {
					tmpBM.AndNot(deleted)
				}
				if tmpBM.IsEmpty() {
					continue
				}
				doc := tmpBM.Minimum()
				if unionBM == nil {
					unionBM = roaring.New()
				} else if sharedUnion {
					unionBM = unionBM.Clone()
					sharedUnion = false
				}
				unionBM.Add(doc)
				sts = append(sts, scoredSegTerm{
					termIdx:   termIdx,
					term:      termCopy,
					singleDoc: doc,
				})
			} else {
				tbm := roaring.New()
				o.OrInto(tbm)
				if deleted != nil {
					tbm.AndNot(deleted)
				}
				if tbm.IsEmpty() {
					continue
				}
				sts = append(sts, scoredSegTerm{
					termIdx:  termIdx,
					term:     termCopy,
					postings: tbm,
				})
				if unionBM == nil {
					// First multi-doc term in this segment; share until another
					// term contributes to the segment union.
					unionBM = tbm
					sharedUnion = true
				} else {
					if sharedUnion {
						unionBM = unionBM.Clone()
						sharedUnion = false
					}
					unionBM.Or(tbm)
				}
			}
		}

		unionBitmaps[segIdx] = unionBM
		segTerms[segIdx] = sts
		if unionBM == nil || sumCard == unionBM.GetCardinality() {
			segDisjoint[segIdx] = true
		} else {
			allDisjoint = false
		}
	}

	return &scoredRangeEntry{
		unionBitmaps: unionBitmaps,
		termCounts:   termCounts,
		segTerms:     segTerms,
		segDisjoint:  segDisjoint,
		allDisjoint:  allDisjoint,
		bytesRead:    bytesRead,
	}, nil
}

func (e *scoredRangeEntry) cacheSize() int {
	sz := 8*len(e.unionBitmaps) + 8*len(e.termCounts) + 24*len(e.segTerms) + len(e.segDisjoint)
	for segIdx, bm := range e.unionBitmaps {
		sts := e.segTerms[segIdx]
		sharedFirst := bm != nil && len(sts) == 1 && sts[0].postings == bm
		if bm != nil && !sharedFirst {
			sz += int(bm.GetSizeInBytes())
		}
		sz += len(sts) * 48
		for _, st := range sts {
			sz += len(st.term)
			if st.postings != nil {
				sz += int(st.postings.GetSizeInBytes())
			}
		}
	}
	return sz
}

type scoredTermSetReader struct {
	snapshot           *IndexSnapshot
	entry              *scoredRangeEntry
	dicts              []segment.TermDictionary
	includeTermVectors bool
	ctx                context.Context

	segOffset int
	unionItrs []roaring.IntPeekable
	lastPos   []int
	segItrs   [][]segment.PostingsIterator

	hasVisited   bool
	maxVisited   uint64
	pending      bool
	pendingSeg   int
	pendingLocal uint64
	bytesRead    uint64
	closed       bool
}

func (r *scoredTermSetReader) TermCounts() []uint64 {
	return r.entry.termCounts
}

func (r *scoredTermSetReader) Disjoint() bool {
	return r.entry.allDisjoint
}

func (r *scoredTermSetReader) Size() int {
	sz := reflectStaticSizeScoredTermSetReader + size.SizeOfPtr +
		len(r.dicts)*size.SizeOfPtr +
		len(r.unionItrs)*size.SizeOfPtr +
		len(r.lastPos)*size.SizeOfInt +
		len(r.segItrs)*size.SizeOfSlice
	for _, it := range r.unionItrs {
		if it != nil {
			sz += reflectStaticSizeRoaringIntIterator
		}
	}
	for _, itrs := range r.segItrs {
		sz += len(itrs) * size.SizeOfPtr
		for _, it := range itrs {
			if it != nil {
				sz += it.Size()
			}
		}
	}
	return sz
}

func (r *scoredTermSetReader) reset() {
	r.segOffset = 0
	for i := range r.unionItrs {
		r.unionItrs[i] = nil
	}
	for i := range r.segItrs {
		if r.segItrs[i] != nil {
			clear(r.segItrs[i])
		}
	}
	r.hasVisited = false
	r.maxVisited = 0
	r.pending = false
}

func (r *scoredTermSetReader) ensureUnionIter(segIdx int) roaring.IntPeekable {
	it := r.unionItrs[segIdx]
	if it == nil {
		bm := r.entry.unionBitmaps[segIdx]
		if bm == nil {
			return nil
		}
		it = bm.Iterator()
		r.unionItrs[segIdx] = it
	}
	return it
}

func (r *scoredTermSetReader) Next(dst []search.ScoredTermMatch) ([]search.ScoredTermMatch, error) {
	r.pending = false
	for r.segOffset < len(r.entry.unionBitmaps) {
		it := r.ensureUnionIter(r.segOffset)
		if it == nil || !it.HasNext() {
			r.segOffset++
			continue
		}
		localDoc := uint64(it.Next())
		return r.matchDoc(r.segOffset, localDoc, dst)
	}
	return nil, nil
}

func (r *scoredTermSetReader) Advance(id index.IndexInternalID,
	dst []search.ScoredTermMatch) ([]search.ScoredTermMatch, error) {
	r.pending = false
	num := id.Value()
	if r.hasVisited && num <= r.maxVisited {
		r.reset()
	}
	r.hasVisited = true
	if num > r.maxVisited {
		r.maxVisited = num
	}

	segIdx, localDoc := r.snapshot.segmentIndexAndLocalDocNumFromGlobal(num)
	if segIdx >= len(r.entry.unionBitmaps) {
		return nil, fmt.Errorf("computed segment index %d out of bounds %d",
			segIdx, len(r.entry.unionBitmaps))
	}
	r.segOffset = segIdx
	it := r.ensureUnionIter(segIdx)
	if it != nil {
		it.AdvanceIfNeeded(uint32(localDoc))
		if it.HasNext() {
			foundLocal := uint64(it.Next())
			return r.matchDoc(segIdx, foundLocal, dst)
		}
	}
	r.segOffset = segIdx + 1
	return r.Next(dst)
}

func (r *scoredTermSetReader) NextDocID(dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	for r.segOffset < len(r.entry.unionBitmaps) {
		it := r.ensureUnionIter(r.segOffset)
		if it == nil || !it.HasNext() {
			r.segOffset++
			continue
		}
		localDoc := uint64(it.Next())
		globalDoc := localDoc + r.snapshot.offsets[r.segOffset]
		r.hasVisited = true
		if globalDoc > r.maxVisited {
			r.maxVisited = globalDoc
		}
		r.pending = true
		r.pendingSeg = r.segOffset
		r.pendingLocal = localDoc
		return index.NewIndexInternalID(dst, globalDoc), true, nil
	}
	r.pending = false
	return nil, false, nil
}

func (r *scoredTermSetReader) AdvanceDocID(id index.IndexInternalID,
	dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	num := id.Value()
	if r.hasVisited && num <= r.maxVisited {
		r.reset()
	}
	r.hasVisited = true
	if num > r.maxVisited {
		r.maxVisited = num
	}

	segIdx, localDoc := r.snapshot.segmentIndexAndLocalDocNumFromGlobal(num)
	if segIdx >= len(r.entry.unionBitmaps) {
		return nil, false, fmt.Errorf("computed segment index %d out of bounds %d",
			segIdx, len(r.entry.unionBitmaps))
	}
	r.segOffset = segIdx
	it := r.ensureUnionIter(segIdx)
	if it != nil {
		it.AdvanceIfNeeded(uint32(localDoc))
		if it.HasNext() {
			foundLocal := uint64(it.Next())
			globalDoc := foundLocal + r.snapshot.offsets[segIdx]
			if globalDoc > r.maxVisited {
				r.maxVisited = globalDoc
			}
			r.pending = true
			r.pendingSeg = segIdx
			r.pendingLocal = foundLocal
			return index.NewIndexInternalID(dst, globalDoc), true, nil
		}
	}
	r.segOffset = segIdx + 1
	return r.NextDocID(dst)
}

func (r *scoredTermSetReader) DecodeCurrent(dst []search.ScoredTermMatch) ([]search.ScoredTermMatch, error) {
	if !r.pending {
		return nil, nil
	}
	r.pending = false
	return r.matchDoc(r.pendingSeg, r.pendingLocal, dst)
}

func (r *scoredTermSetReader) matchDoc(segIdx int, localDoc uint64,
	dst []search.ScoredTermMatch) ([]search.ScoredTermMatch, error) {
	sts := r.entry.segTerms[segIdx]
	globalDoc := localDoc + r.snapshot.offsets[segIdx]
	r.hasVisited = true
	if globalDoc > r.maxVisited {
		r.maxVisited = globalDoc
	}
	local32 := uint32(localDoc)

	if r.entry.segDisjoint[segIdx] {
		pos := r.lastPos[segIdx]
		if pos < len(sts) && sts[pos].contains(local32) {
			var err error
			dst, err = r.appendMatch(segIdx, pos, localDoc, globalDoc, dst, 0)
			if err != nil {
				return nil, err
			}
			return dst[:1], nil
		}
		for i := range sts {
			if i == pos {
				continue
			}
			if sts[i].contains(local32) {
				r.lastPos[segIdx] = i
				var err error
				dst, err = r.appendMatch(segIdx, i, localDoc, globalDoc, dst, 0)
				if err != nil {
					return nil, err
				}
				return dst[:1], nil
			}
		}
		return nil, nil
	}

	n := 0
	for i := range sts {
		if sts[i].contains(local32) {
			var err error
			dst, err = r.appendMatch(segIdx, i, localDoc, globalDoc, dst, n)
			if err != nil {
				return nil, err
			}
			n++
		}
	}
	if n == 0 {
		return nil, nil
	}
	return dst[:n], nil
}

func (r *scoredTermSetReader) appendMatch(segIdx, pos int,
	localDoc, globalDoc uint64, dst []search.ScoredTermMatch, n int) ([]search.ScoredTermMatch, error) {
	if r.segItrs[segIdx] == nil {
		r.segItrs[segIdx] = make([]segment.PostingsIterator, len(r.entry.segTerms[segIdx]))
	}
	iter := r.segItrs[segIdx][pos]
	if iter == nil {
		st := &r.entry.segTerms[segIdx][pos]
		deleted := r.snapshot.segment[segIdx].deleted
		pl, err := r.dicts[segIdx].PostingsList(st.term, deleted, nil)
		if err != nil {
			return nil, err
		}
		r.bytesRead += pl.BytesRead()
		iter = pl.Iterator(true, true, r.includeTermVectors, nil)
		r.bytesRead += iter.BytesRead()
		r.segItrs[segIdx][pos] = iter
	}
	prevBytes := iter.BytesRead()
	posting, err := iter.Advance(localDoc)
	if err != nil {
		return nil, err
	}
	if curBytes := iter.BytesRead(); curBytes > prevBytes {
		r.bytesRead += curBytes - prevBytes
	}
	if posting == nil || posting.Number() != localDoc {
		return nil, fmt.Errorf("scored term set reader: expected doc %d in segment %d", localDoc, segIdx)
	}
	if n >= len(dst) {
		if n < cap(dst) {
			dst = dst[:n+1]
		} else {
			dst = append(dst, search.ScoredTermMatch{})
		}
	}
	m := &dst[n]
	m.TermIdx = r.entry.segTerms[segIdx][pos].termIdx
	populateTermFieldDoc(posting, globalDoc, r.includeTermVectors, &m.Doc)
	return dst, nil
}

func populateTermFieldDoc(next segment.Posting, globalDoc uint64,
	includeTermVectors bool, rv *index.TermFieldDoc) {
	rv.ID = index.NewIndexInternalID(rv.ID, globalDoc)
	rv.Term = ""
	rv.Freq = next.Frequency()
	rv.Norm = next.Norm()
	if includeTermVectors {
		locs := next.Locations()
		if cap(rv.Vectors) < len(locs) {
			rv.Vectors = make([]*index.TermFieldVector, len(locs))
			backing := make([]index.TermFieldVector, len(locs))
			for i := range backing {
				rv.Vectors[i] = &backing[i]
			}
		}
		rv.Vectors = rv.Vectors[:len(locs)]
		for i, loc := range locs {
			*rv.Vectors[i] = index.TermFieldVector{
				Start:          loc.Start(),
				End:            loc.End(),
				Pos:            loc.Pos(),
				ArrayPositions: loc.ArrayPositions(),
				Field:          loc.Field(),
			}
		}
	} else {
		rv.Vectors = rv.Vectors[:0]
	}
}

func (r *scoredTermSetReader) Close() error {
	if r.closed {
		return nil
	}
	r.closed = true
	if r.ctx != nil && r.bytesRead > 0 {
		if fn := r.ctx.Value(search.SearchIOStatsCallbackKey); fn != nil {
			fn.(search.SearchIOStatsCallbackFunc)(r.bytesRead)
		}
		search.RecordSearchCost(r.ctx, search.AddM, r.bytesRead)
	}
	if r.snapshot != nil && r.snapshot.parent != nil {
		atomic.AddUint64(&r.snapshot.parent.stats.TotTermSearchersFinished, uint64(1))
	}
	return nil
}
