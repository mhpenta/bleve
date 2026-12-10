//  Copyright (c) 2014 Couchbase, Inc.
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

package searcher

import (
	"context"
	"math"
	"reflect"
	"sort"

	"github.com/blevesearch/bleve/v2/search"
	"github.com/blevesearch/bleve/v2/search/scorer"
	"github.com/blevesearch/bleve/v2/size"
	index "github.com/blevesearch/bleve_index_api"
)

var reflectStaticSizeConjunctionSearcher int

func init() {
	var cs ConjunctionSearcher
	reflectStaticSizeConjunctionSearcher = int(reflect.TypeOf(cs).Size())
}

type ConjunctionSearcher struct {
	indexReader index.IndexReader
	searchers   []search.Searcher
	twoPhase    []search.TwoPhaseSearcher
	queryNorm   float64
	currs       []*search.DocumentMatch
	currIDs     []index.IndexInternalID
	hasCurr     []bool
	maxIDIdx    int
	scorer      *scorer.ConjunctionQueryScorer
	initialized bool
	needNext    bool
	aligned     bool
	done        bool
	lastID      index.IndexInternalID
	options     search.SearcherOptions
	bytesRead   uint64
}

func NewConjunctionSearcher(ctx context.Context, indexReader index.IndexReader,
	qsearchers []search.Searcher, options search.SearcherOptions) (
	search.Searcher, error,
) {
	// build the sorted downstream searchers
	searchers := make(OrderedSearcherList, len(qsearchers))
	copy(searchers, qsearchers)
	sort.Sort(searchers)

	// attempt the "unadorned" conjunction optimization only when we
	// do not need extra information like freq-norm's or term vectors
	if len(searchers) > 1 &&
		options.Score == "none" && !options.IncludeTermVectors {
		rv, err := optimizeCompositeSearcher(ctx, "conjunction:unadorned",
			indexReader, searchers, options)
		if err != nil || rv != nil {
			return rv, err
		}
	}

	// build our searcher
	rv := ConjunctionSearcher{
		indexReader: indexReader,
		options:     options,
		searchers:   searchers,
		scorer:      scorer.NewConjunctionQueryScorer(options),
	}
	rv.computeQueryNorm()

	// attempt push-down conjunction optimization when there's >1 searchers
	if len(searchers) > 1 {
		opt, err := optimizeCompositeSearcher(ctx, "conjunction",
			indexReader, searchers, options)
		if err != nil || opt != nil {
			return opt, err
		}
	}

	n := len(searchers)
	rv.currs = make([]*search.DocumentMatch, n)
	rv.twoPhase = make([]search.TwoPhaseSearcher, n)
	rv.currIDs = make([]index.IndexInternalID, n)
	rv.hasCurr = make([]bool, n)
	idBuf := make([]byte, n*8)
	for i, child := range searchers {
		rv.currIDs[i] = idBuf[i*8 : i*8 : (i+1)*8]
		if tp, ok := child.(search.TwoPhaseSearcher); ok {
			rv.twoPhase[i] = tp
		}
	}

	return &rv, nil
}

func (s *ConjunctionSearcher) computeQueryNorm() {
	// first calculate sum of squared weights
	sumOfSquaredWeights := 0.0
	for _, searcher := range s.searchers {
		sumOfSquaredWeights += searcher.Weight()
	}
	// now compute query norm from this
	s.queryNorm = 1.0 / math.Sqrt(sumOfSquaredWeights)
	// finally tell all the downstream searchers the norm
	for _, searcher := range s.searchers {
		searcher.SetQueryNorm(s.queryNorm)
	}
}

func (s *ConjunctionSearcher) Size() int {
	sizeInBytes := reflectStaticSizeConjunctionSearcher + size.SizeOfPtr +
		s.scorer.Size()

	for _, entry := range s.searchers {
		sizeInBytes += entry.Size()
	}

	for _, entry := range s.currs {
		if entry != nil {
			sizeInBytes += entry.Size()
		}
	}

	return sizeInBytes
}

func (s *ConjunctionSearcher) resetCurrs(ctx *search.SearchContext) {
	for i, c := range s.currs {
		if c != nil {
			ctx.DocumentMatchPool.Put(c)
			s.currs[i] = nil
		}
		s.hasCurr[i] = false
	}
	s.aligned = false
}

func (s *ConjunctionSearcher) Weight() float64 {
	var rv float64
	for _, searcher := range s.searchers {
		rv += searcher.Weight()
	}
	return rv
}

func (s *ConjunctionSearcher) SetQueryNorm(qnorm float64) {
	for _, searcher := range s.searchers {
		searcher.SetQueryNorm(qnorm)
	}
}

func (s *ConjunctionSearcher) Next(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	for {
		_, ok, err := s.NextDocID(ctx, nil)
		if err != nil || !ok {
			return nil, err
		}
		dm, err := s.ConfirmCurrent(ctx)
		if err != nil || dm != nil {
			return dm, err
		}
	}
}

func (s *ConjunctionSearcher) Advance(ctx *search.SearchContext, ID index.IndexInternalID) (*search.DocumentMatch, error) {
	_, ok, err := s.AdvanceDocID(ctx, ID, nil)
	if err != nil || !ok {
		return nil, err
	}
	dm, err := s.ConfirmCurrent(ctx)
	if err != nil || dm != nil {
		return dm, err
	}
	return s.Next(ctx)
}

func (s *ConjunctionSearcher) NextDocID(ctx *search.SearchContext, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	if s.done || len(s.searchers) == 0 {
		return nil, false, nil
	}
	if s.aligned {
		s.resetCurrs(ctx)
		s.needNext = true
	}
	if !s.initialized || s.needNext {
		s.needNext = false
		if err := s.nextChild(ctx, 0); err != nil {
			return nil, false, err
		}
		s.initialized = true
		if !s.hasCurr[0] {
			s.done = true
			return nil, false, nil
		}
		s.maxIDIdx = 0
	}
	ok, err := s.findMatchDocID(ctx)
	if err != nil || !ok {
		return nil, false, err
	}
	if dst == nil {
		return s.lastID, true, nil
	}
	return index.NewIndexInternalIDFrom(dst, s.lastID), true, nil
}

func (s *ConjunctionSearcher) AdvanceDocID(ctx *search.SearchContext, ID index.IndexInternalID, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	if len(s.searchers) == 0 {
		return nil, false, nil
	}
	if s.aligned {
		s.resetCurrs(ctx)
		s.needNext = true
	}
	if s.done && (len(s.lastID) == 0 || ID.Compare(s.lastID) > 0) {
		return nil, false, nil
	}
	if !s.initialized || s.needNext || s.done {
		wasNeedNext := s.needNext
		s.needNext = false
		s.done = false
		var err error
		if wasNeedNext && ID.Compare(s.lastID) <= 0 {
			err = s.nextChild(ctx, 0)
		} else {
			err = s.advanceChild(ctx, 0, ID)
		}
		if err != nil {
			return nil, false, err
		}
		s.initialized = true
		if !s.hasCurr[0] {
			s.done = true
			return nil, false, nil
		}
		s.maxIDIdx = 0
		ok, err := s.findMatchDocID(ctx)
		if err != nil || !ok {
			return nil, false, err
		}
		if dst == nil {
		return s.lastID, true, nil
	}
	return index.NewIndexInternalIDFrom(dst, s.lastID), true, nil
	}
	for i := range s.searchers {
		if s.hasCurr[i] && s.currIDs[i].Compare(ID) >= 0 {
			continue
		}
		if err := s.advanceChild(ctx, i, ID); err != nil {
			return nil, false, err
		}
		if !s.hasCurr[i] {
			s.resetCurrs(ctx)
			s.done = true
			return nil, false, nil
		}
		if !s.hasCurr[s.maxIDIdx] || s.currIDs[i].Compare(s.currIDs[s.maxIDIdx]) > 0 {
			s.maxIDIdx = i
			ID = s.currIDs[i]
		}
	}
	ok, err := s.findMatchDocID(ctx)
	if err != nil || !ok {
		return nil, false, err
	}
	if dst == nil {
		return s.lastID, true, nil
	}
	return index.NewIndexInternalIDFrom(dst, s.lastID), true, nil
}

func (s *ConjunctionSearcher) findMatchDocID(ctx *search.SearchContext) (bool, error) {
OUTER:
	for s.maxIDIdx < len(s.hasCurr) && s.hasCurr[s.maxIDIdx] {
		maxID := s.currIDs[s.maxIDIdx]

		i := 0
		for i < len(s.hasCurr) {
			if i == s.maxIDIdx {
				i++
				continue
			}

			if !s.hasCurr[i] {
				if err := s.advanceChild(ctx, i, maxID); err != nil {
					return false, err
				}
				if !s.hasCurr[i] {
					s.resetCurrs(ctx)
					s.done = true
					return false, nil
				}
			}

			cmp := maxID.Compare(s.currIDs[i])
			if cmp == 0 {
				i++
				continue
			}

			if cmp < 0 {
				s.maxIDIdx = i
				maxID = s.currIDs[s.maxIDIdx]
				for x := 0; x < i; x++ {
					if err := s.advanceChild(ctx, x, maxID); err != nil {
						return false, err
					}
					if !s.hasCurr[x] {
						s.resetCurrs(ctx)
						s.done = true
						return false, nil
					}
					if s.currIDs[x].Compare(maxID) > 0 {
						s.maxIDIdx = x
						continue OUTER
					}
				}
				continue OUTER
			}

			if err := s.advanceChild(ctx, i, maxID); err != nil {
				return false, err
			}
			if !s.hasCurr[i] {
				s.resetCurrs(ctx)
				s.done = true
				return false, nil
			}
		}

		s.aligned = true
		s.lastID = index.NewIndexInternalIDFrom(s.lastID, maxID)
		return true, nil
	}
	s.resetCurrs(ctx)
	s.done = true
	return false, nil
}

func (s *ConjunctionSearcher) ConfirmCurrent(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	if !s.aligned {
		return nil, nil
	}
	s.aligned = false

	for i := range s.searchers {
		if s.twoPhase[i] != nil {
			dm, err := s.twoPhase[i].ConfirmCurrent(ctx)
			if err != nil {
				s.resetCurrs(ctx)
				s.needNext = true
				return nil, err
			}
			if dm == nil {
				// Secondary verification (e.g. positional/interval check) rejected this doc.
				s.resetCurrs(ctx)
				s.needNext = true
				return nil, nil
			}
			s.currs[i] = dm
		}
	}

	rv := s.scorer.Score(ctx, s.currs)
	for i := range s.currs {
		if s.currs[i] != rv {
			ctx.DocumentMatchPool.Put(s.currs[i])
		}
		s.currs[i] = nil
		s.hasCurr[i] = false
	}
	s.needNext = true
	return rv, nil
}

func (s *ConjunctionSearcher) nextChild(ctx *search.SearchContext, i int) error {
	if s.twoPhase[i] != nil {
		id, ok, err := s.twoPhase[i].NextDocID(ctx, s.currIDs[i])
		if err != nil {
			s.hasCurr[i] = false
			return err
		}
		s.hasCurr[i] = ok
		if ok {
			s.currIDs[i] = id
		}
		return nil
	}
	if s.currs[i] != nil {
		ctx.DocumentMatchPool.Put(s.currs[i])
		s.currs[i] = nil
	}
	dm, err := s.searchers[i].Next(ctx)
	if err != nil {
		s.hasCurr[i] = false
		return err
	}
	s.currs[i] = dm
	s.hasCurr[i] = dm != nil
	if dm != nil {
		s.currIDs[i] = dm.IndexInternalID
	}
	return nil
}

func (s *ConjunctionSearcher) advanceChild(ctx *search.SearchContext, i int, ID index.IndexInternalID) error {
	if s.twoPhase[i] != nil {
		id, ok, err := s.twoPhase[i].AdvanceDocID(ctx, ID, s.currIDs[i])
		if err != nil {
			s.hasCurr[i] = false
			return err
		}
		s.hasCurr[i] = ok
		if ok {
			s.currIDs[i] = id
		}
		return nil
	}
	if s.currs[i] != nil {
		ctx.DocumentMatchPool.Put(s.currs[i])
		s.currs[i] = nil
	}
	dm, err := s.searchers[i].Advance(ctx, ID)
	if err != nil {
		s.hasCurr[i] = false
		return err
	}
	s.currs[i] = dm
	s.hasCurr[i] = dm != nil
	if dm != nil {
		s.currIDs[i] = dm.IndexInternalID
	}
	return nil
}

func (s *ConjunctionSearcher) Count() uint64 {
	// for now return a worst case
	var sum uint64
	for _, searcher := range s.searchers {
		sum += searcher.Count()
	}
	return sum
}

func (s *ConjunctionSearcher) Close() (rv error) {
	for _, searcher := range s.searchers {
		err := searcher.Close()
		if err != nil && rv == nil {
			rv = err
		}
	}
	return rv
}

func (s *ConjunctionSearcher) Min() int {
	return 0
}

func (s *ConjunctionSearcher) DocumentMatchPoolSize() int {
	rv := len(s.currs)
	for _, s := range s.searchers {
		rv += s.DocumentMatchPoolSize()
	}
	return rv
}
