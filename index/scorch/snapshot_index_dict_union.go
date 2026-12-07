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
	"sync/atomic"

	"github.com/RoaringBitmap/roaring/v2"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
	segment "github.com/blevesearch/scorch_segment_api/v2"
)

// postingsListOrInto is implemented by segment postings lists (zapx) that
// can OR their documents, ignoring deletions, into a caller-owned bitmap.
type postingsListOrInto interface {
	OrInto(receiver *roaring.Bitmap)
}

// UnadornedTermsReader returns a term field reader over the documents that
// contain any of terms in this dictionary's field, without frequencies,
// norms or locations. It matches the same documents as the
// "disjunction:unadorned" optimization of one term searcher per term
// (OptimizeTFRDisjunctionUnadorned), but builds each segment's bitmap
// directly: one postings lookup per term per segment into one reused
// postings list, an in-place OR into a bitmap this reader owns, and one
// deletion mask per segment instead of one per term. Segment data is only
// read.
//
// It returns nil, nil when the optimization doesn't apply (it is disabled,
// the dictionary wasn't opened for random lookup, the field's index data was
// updated, or a segment can't OR its postings), and the caller should build
// the term searchers as usual.
func (i *IndexSnapshotFieldDict) UnadornedTermsReader(ctx context.Context,
	terms [][]byte) (index.TermFieldReader, error) {
	if !OptimizeDisjunctionUnadorned || i.snapshot == nil ||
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

	oTFR := i.snapshot.unadornedTermFieldReader(
		OptimizeTFRDisjunctionUnadornedTerm, OptimizeTFRDisjunctionUnadornedField)

	// The snapshot doesn't change, so neither do the segments' unions for
	// these terms: searches that repeat a filter build them once. A
	// remembered union reports the bytes its first build read, so IO stats
	// and search cost don't depend on whether it was remembered.
	key := lookupCacheKey(nil, 'u', i.field, terms)
	if v, ok := i.snapshot.lookups.get(key); ok {
		u := v.(*unadornedUnion)
		for segIdx, bm := range u.bitmaps {
			oTFR.iterators[segIdx] = unadornedSegmentIterator(bm)
		}
		i.reportUnadornedTermsRead(ctx, u.bytesRead)
		return oTFR, nil
	}

	bitmaps := make([]*roaring.Bitmap, len(bySegment))
	var bytesRead uint64
	for segIdx, dict := range bySegment {
		var pl segment.PostingsList
		var bm *roaring.Bitmap
		for _, term := range terms {
			var err error
			pl, err = dict.PostingsList(term, nil, pl)
			if err != nil {
				return nil, err
			}
			bytesRead += pl.BytesRead()
			o, ok := pl.(postingsListOrInto)
			if !ok {
				return nil, nil
			}
			if bm == nil {
				bm = roaring.New()
			}
			o.OrInto(bm)
		}
		if bm != nil {
			if deleted := i.snapshot.segment[segIdx].deleted; deleted != nil {
				bm.AndNot(deleted)
			}
		}
		bitmaps[segIdx] = bm
		oTFR.iterators[segIdx] = unadornedSegmentIterator(bm)
	}

	size := 8 * len(bitmaps)
	for _, bm := range bitmaps {
		if bm != nil {
			size += int(bm.GetSizeInBytes())
		}
	}
	i.snapshot.lookups.put(key, &unadornedUnion{bitmaps: bitmaps, bytesRead: bytesRead}, size)

	i.reportUnadornedTermsRead(ctx, bytesRead)
	return oTFR, nil
}

// unadornedUnion is a remembered UnadornedTermsReader result: each segment's
// documents (nil for none), deletions removed, and the bytes read to build
// them. The bitmaps are shared by every reader built from it and are only
// read.
type unadornedUnion struct {
	bitmaps   []*roaring.Bitmap
	bytesRead uint64
}

func (i *IndexSnapshotFieldDict) reportUnadornedTermsRead(ctx context.Context,
	bytesRead uint64) {
	// The per-term readers this replaces would have reported the bytes they
	// read when closed.
	if ctx != nil {
		if fn := ctx.Value(search.SearchIOStatsCallbackKey); fn != nil {
			fn.(search.SearchIOStatsCallbackFunc)(bytesRead)
		}
		search.RecordSearchCost(ctx, search.AddM, bytesRead)
	}
	atomic.AddUint64(&i.snapshot.parent.stats.TotTermSearchersStarted, uint64(1))
}
