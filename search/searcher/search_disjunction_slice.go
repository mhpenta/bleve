//  Copyright (c) 2018 Couchbase, Inc.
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

var reflectStaticSizeDisjunctionSliceSearcher int

func init() {
	var ds DisjunctionSliceSearcher
	reflectStaticSizeDisjunctionSliceSearcher = int(reflect.TypeOf(ds).Size())
}

type DisjunctionSliceSearcher struct {
	indexReader            index.IndexReader
	searchers              []search.Searcher
	twoPhase               []search.TwoPhaseSearcher
	originalPos            []int
	numSearchers           int
	queryNorm              float64
	retrieveScoreBreakdown bool
	currs                  []*search.DocumentMatch
	currIDs                []index.IndexInternalID
	hasCurr                []bool
	scorer                 *scorer.DisjunctionQueryScorer
	min                    int
	matching               []*search.DocumentMatch
	matchingIdxs           []int
	confirmedIdxs          []int
	needNext               []int
	exhausted              []bool
	lastID                 index.IndexInternalID
	hasLastID              bool
	initialized            bool
	aligned                bool
	bytesRead              uint64
}

func newDisjunctionSliceSearcher(ctx context.Context, indexReader index.IndexReader,
	qsearchers []search.Searcher, min float64, options search.SearcherOptions,
	limit bool) (
	*DisjunctionSliceSearcher, error,
) {
	if limit && tooManyClauses(len(qsearchers)) {
		return nil, tooManyClausesErr("", len(qsearchers))
	}

	var searchers OrderedSearcherList
	var originalPos []int
	var retrieveScoreBreakdown bool
	if ctx != nil {
		retrieveScoreBreakdown, _ = ctx.Value(search.IncludeScoreBreakdownKey).(bool)
	}

	if retrieveScoreBreakdown {
		// needed only when kNN is in picture
		sortedSearchers := &OrderedPositionalSearcherList{
			searchers: make([]search.Searcher, len(qsearchers)),
			index:     make([]int, len(qsearchers)),
		}
		for i, searcher := range qsearchers {
			sortedSearchers.searchers[i] = searcher
			sortedSearchers.index[i] = i
		}
		sort.Sort(sortedSearchers)
		searchers = sortedSearchers.searchers
		originalPos = sortedSearchers.index
	} else {
		searchers = make(OrderedSearcherList, len(qsearchers))
		copy(searchers, qsearchers)
		sort.Sort(searchers)
	}

	rv := DisjunctionSliceSearcher{
		indexReader:            indexReader,
		searchers:              searchers,
		originalPos:            originalPos,
		numSearchers:           len(searchers),
		currs:                  make([]*search.DocumentMatch, len(searchers)),
		scorer:                 scorer.NewDisjunctionQueryScorer(options),
		min:                    int(min),
		retrieveScoreBreakdown: retrieveScoreBreakdown,

		matching:     make([]*search.DocumentMatch, len(searchers)),
		matchingIdxs: make([]int, len(searchers)),
		needNext:     make([]int, 0, len(searchers)),
		exhausted:    make([]bool, len(searchers)),
	}
	rv.computeQueryNorm()
	return &rv, nil
}

func (s *DisjunctionSliceSearcher) ensureTwoPhase() {
	if s.twoPhase != nil {
		return
	}
	n := len(s.searchers)
	s.twoPhase = make([]search.TwoPhaseSearcher, n)
	s.currIDs = make([]index.IndexInternalID, n)
	s.hasCurr = make([]bool, n)
	if s.retrieveScoreBreakdown {
		s.confirmedIdxs = make([]int, 0, n)
	}
	idBuf := make([]byte, n*8)
	for i, child := range s.searchers {
		s.currIDs[i] = idBuf[i*8 : i*8 : (i+1)*8]
		if tp, ok := child.(search.TwoPhaseSearcher); ok {
			s.twoPhase[i] = tp
		}
	}
}

func (s *DisjunctionSliceSearcher) computeQueryNorm() {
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

func (s *DisjunctionSliceSearcher) Size() int {
	sizeInBytes := reflectStaticSizeDisjunctionSliceSearcher + size.SizeOfPtr +
		s.scorer.Size()

	for _, entry := range s.searchers {
		sizeInBytes += entry.Size()
	}

	for _, entry := range s.currs {
		if entry != nil {
			sizeInBytes += entry.Size()
		}
	}

	for _, entry := range s.matching {
		if entry != nil {
			sizeInBytes += entry.Size()
		}
	}

	sizeInBytes += len(s.matchingIdxs) * size.SizeOfInt
	sizeInBytes += len(s.originalPos) * size.SizeOfInt

	return sizeInBytes
}

func (s *DisjunctionSliceSearcher) nextChild(ctx *search.SearchContext, i int) error {
	if s.twoPhase[i] != nil {
		id, ok, err := s.twoPhase[i].NextDocID(ctx, s.currIDs[i])
		if err != nil {
			s.hasCurr[i] = false
			s.exhausted[i] = true
			return err
		}
		s.hasCurr[i] = ok
		s.exhausted[i] = !ok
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
		s.exhausted[i] = true
		return err
	}
	s.currs[i] = dm
	s.hasCurr[i] = dm != nil
	s.exhausted[i] = dm == nil
	if dm != nil {
		s.currIDs[i] = dm.IndexInternalID
	}
	return nil
}

func (s *DisjunctionSliceSearcher) advanceChild(ctx *search.SearchContext, i int, ID index.IndexInternalID) error {
	if s.twoPhase[i] != nil {
		id, ok, err := s.twoPhase[i].AdvanceDocID(ctx, ID, s.currIDs[i])
		if err != nil {
			s.hasCurr[i] = false
			s.exhausted[i] = true
			return err
		}
		s.hasCurr[i] = ok
		s.exhausted[i] = !ok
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
		s.exhausted[i] = true
		return err
	}
	s.currs[i] = dm
	s.hasCurr[i] = dm != nil
	s.exhausted[i] = dm == nil
	if dm != nil {
		s.currIDs[i] = dm.IndexInternalID
	}
	return nil
}

func (s *DisjunctionSliceSearcher) initSearchers(ctx *search.SearchContext) error {
	for i := range s.searchers {
		if err := s.nextChild(ctx, i); err != nil {
			return err
		}
	}
	s.updateMatches()
	s.initialized = true
	return nil
}

func (s *DisjunctionSliceSearcher) flushNeedNext(ctx *search.SearchContext) error {
	if len(s.needNext) == 0 {
		return nil
	}
	for _, i := range s.needNext {
		if err := s.nextChild(ctx, i); err != nil {
			return err
		}
	}
	s.needNext = s.needNext[:0]
	s.updateMatches()
	return nil
}

func (s *DisjunctionSliceSearcher) consumeAligned(ctx *search.SearchContext) {
	s.aligned = false
	s.needNext = append(s.needNext[:0], s.matchingIdxs...)
	for _, i := range s.matchingIdxs {
		if s.currs[i] != nil {
			ctx.DocumentMatchPool.Put(s.currs[i])
			s.currs[i] = nil
		}
		s.hasCurr[i] = false
	}
	s.matching = s.matching[:0]
	s.matchingIdxs = s.matchingIdxs[:0]
}

func (s *DisjunctionSliceSearcher) updateMatches() {
	matchingIdxs := s.matchingIdxs[:0]
	var minID index.IndexInternalID

	for i := 0; i < len(s.hasCurr); i++ {
		if !s.hasCurr[i] {
			continue
		}
		id := s.currIDs[i]
		if len(matchingIdxs) > 0 {
			cmp := id.Compare(minID)
			if cmp > 0 {
				continue
			}
			if cmp < 0 {
				matchingIdxs = matchingIdxs[:0]
				minID = id
			}
		} else {
			minID = id
		}
		matchingIdxs = append(matchingIdxs, i)
	}

	s.matchingIdxs = matchingIdxs
}

func (s *DisjunctionSliceSearcher) Weight() float64 {
	var rv float64
	for _, searcher := range s.searchers {
		rv += searcher.Weight()
	}
	return rv
}

func (s *DisjunctionSliceSearcher) SetQueryNorm(qnorm float64) {
	for _, searcher := range s.searchers {
		searcher.SetQueryNorm(qnorm)
	}
}

func (s *DisjunctionSliceSearcher) initSearchersEager(ctx *search.SearchContext) error {
	var err error
	for i, searcher := range s.searchers {
		if s.currs[i] != nil {
			ctx.DocumentMatchPool.Put(s.currs[i])
		}
		s.currs[i], err = searcher.Next(ctx)
		if err != nil {
			return err
		}
		s.exhausted[i] = s.currs[i] == nil
	}
	s.updateMatchesEager()
	s.initialized = true
	return nil
}

func (s *DisjunctionSliceSearcher) flushNeedNextEager(ctx *search.SearchContext) error {
	if len(s.needNext) == 0 {
		return nil
	}
	var err error
	for _, i := range s.needNext {
		s.currs[i], err = s.searchers[i].Next(ctx)
		if err != nil {
			return err
		}
		s.exhausted[i] = s.currs[i] == nil
	}
	s.needNext = s.needNext[:0]
	s.updateMatchesEager()
	return nil
}

func (s *DisjunctionSliceSearcher) updateMatchesEager() {
	matching := s.matching[:0]
	matchingIdxs := s.matchingIdxs[:0]

	for i := 0; i < len(s.currs); i++ {
		curr := s.currs[i]
		if curr == nil {
			continue
		}
		if len(matching) > 0 {
			cmp := curr.IndexInternalID.Compare(matching[0].IndexInternalID)
			if cmp > 0 {
				continue
			}
			if cmp < 0 {
				matching = matching[:0]
				matchingIdxs = matchingIdxs[:0]
			}
		}
		matching = append(matching, curr)
		matchingIdxs = append(matchingIdxs, i)
	}
	s.matching = matching
	s.matchingIdxs = matchingIdxs
}

func (s *DisjunctionSliceSearcher) Next(ctx *search.SearchContext) (
	*search.DocumentMatch, error,
) {
	if s.twoPhase != nil {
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
	if !s.initialized {
		if err := s.initSearchersEager(ctx); err != nil {
			return nil, err
		}
	} else if len(s.needNext) > 0 {
		if err := s.flushNeedNextEager(ctx); err != nil {
			return nil, err
		}
	}
	var err error
	var rv *search.DocumentMatch

	for len(s.matching) > 0 {
		if len(s.matching) >= s.min {
			if s.retrieveScoreBreakdown {
				rv = s.scorer.ScoreAndExplBreakdown(ctx, s.matching, s.matchingIdxs, s.originalPos, s.numSearchers)
			} else {
				rv = s.scorer.Score(ctx, s.matching, len(s.matching), s.numSearchers)
			}
			s.lastID = index.NewIndexInternalIDFrom(s.lastID, rv.IndexInternalID)
			s.hasLastID = true
			s.needNext = append(s.needNext[:0], s.matchingIdxs...)
			for _, i := range s.matchingIdxs {
				if s.currs[i] != rv {
					ctx.DocumentMatchPool.Put(s.currs[i])
				}
				s.currs[i] = nil
			}
			s.matching = s.matching[:0]
			s.matchingIdxs = s.matchingIdxs[:0]
			return rv, nil
		}

		for _, i := range s.matchingIdxs {
			ctx.DocumentMatchPool.Put(s.currs[i])
			s.currs[i], err = s.searchers[i].Next(ctx)
			if err != nil {
				return nil, err
			}
			s.exhausted[i] = s.currs[i] == nil
		}
		s.updateMatchesEager()
	}
	return nil, nil
}

func (s *DisjunctionSliceSearcher) Advance(ctx *search.SearchContext,
	ID index.IndexInternalID,
) (*search.DocumentMatch, error) {
	if s.twoPhase != nil {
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
	var err error
	if !s.initialized {
		for i, searcher := range s.searchers {
			s.currs[i], err = searcher.Advance(ctx, ID)
			if err != nil {
				return nil, err
			}
			s.exhausted[i] = s.currs[i] == nil
		}
		s.initialized = true
		s.updateMatchesEager()
		return s.Next(ctx)
	}

	forward := !s.hasLastID || ID.Compare(s.lastID) > 0
	if len(s.needNext) > 0 {
		if !forward {
			if err = s.flushNeedNextEager(ctx); err != nil {
				return nil, err
			}
		} else {
			s.needNext = s.needNext[:0]
		}
	}

	for i, searcher := range s.searchers {
		if s.currs[i] != nil {
			if s.currs[i].IndexInternalID.Compare(ID) >= 0 {
				continue
			}
			ctx.DocumentMatchPool.Put(s.currs[i])
			s.currs[i] = nil
		} else if forward && s.exhausted[i] {
			continue
		}
		s.currs[i], err = searcher.Advance(ctx, ID)
		if err != nil {
			return nil, err
		}
		s.exhausted[i] = s.currs[i] == nil
	}

	s.updateMatchesEager()
	return s.Next(ctx)
}

func (s *DisjunctionSliceSearcher) NextDocID(ctx *search.SearchContext, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	s.ensureTwoPhase()
	if s.aligned {
		s.consumeAligned(ctx)
	}
	if !s.initialized {
		if err := s.initSearchers(ctx); err != nil {
			return nil, false, err
		}
	} else if len(s.needNext) > 0 {
		if err := s.flushNeedNext(ctx); err != nil {
			return nil, false, err
		}
	}

	for len(s.matchingIdxs) > 0 {
		if len(s.matchingIdxs) >= s.min {
			minID := s.currIDs[s.matchingIdxs[0]]
			s.lastID = index.NewIndexInternalIDFrom(s.lastID, minID)
			s.hasLastID = true
			s.aligned = true
			if dst == nil {
				return s.lastID, true, nil
			}
			return index.NewIndexInternalIDFrom(dst, minID), true, nil
		}

		// Below min: advance all matched children via Next and keep scanning.
		for _, i := range s.matchingIdxs {
			if err := s.nextChild(ctx, i); err != nil {
				return nil, false, err
			}
		}
		s.updateMatches()
	}
	return nil, false, nil
}

func (s *DisjunctionSliceSearcher) AdvanceDocID(ctx *search.SearchContext,
	ID index.IndexInternalID, dst index.IndexInternalID,
) (index.IndexInternalID, bool, error) {
	s.ensureTwoPhase()
	if s.aligned {
		s.consumeAligned(ctx)
	}
	if !s.initialized {
		for i := range s.searchers {
			if err := s.advanceChild(ctx, i, ID); err != nil {
				return nil, false, err
			}
		}
		s.initialized = true
		s.updateMatches()
		return s.NextDocID(ctx, dst)
	}

	forward := !s.hasLastID || ID.Compare(s.lastID) > 0
	if len(s.needNext) > 0 {
		if !forward {
			if err := s.flushNeedNext(ctx); err != nil {
				return nil, false, err
			}
		} else {
			s.needNext = s.needNext[:0]
		}
	}

	for i := range s.searchers {
		if s.hasCurr[i] {
			if s.currIDs[i].Compare(ID) >= 0 {
				continue
			}
		} else if forward && s.exhausted[i] {
			continue
		}
		if err := s.advanceChild(ctx, i, ID); err != nil {
			return nil, false, err
		}
	}

	s.updateMatches()
	return s.NextDocID(ctx, dst)
}

func (s *DisjunctionSliceSearcher) ConfirmCurrent(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	if !s.aligned {
		return nil, nil
	}
	s.aligned = false

	confirmed := s.matching[:0]
	confirmedIdxs := s.confirmedIdxs[:0]
	for _, i := range s.matchingIdxs {
		var dm *search.DocumentMatch
		if s.twoPhase[i] != nil {
			var err error
			dm, err = s.twoPhase[i].ConfirmCurrent(ctx)
			if err != nil {
				for _, c := range confirmed {
					ctx.DocumentMatchPool.Put(c)
				}
				s.consumeAligned(ctx)
				return nil, err
			}
		} else {
			dm = s.currs[i]
			s.currs[i] = nil
		}
		if dm != nil {
			confirmed = append(confirmed, dm)
			if s.retrieveScoreBreakdown {
				confirmedIdxs = append(confirmedIdxs, i)
			}
		}
	}

	// Record matched children for deferred advancement and clear current slots.
	s.needNext = append(s.needNext[:0], s.matchingIdxs...)
	for _, i := range s.matchingIdxs {
		s.hasCurr[i] = false
	}
	s.matching = s.matching[:0]
	s.matchingIdxs = s.matchingIdxs[:0]

	if len(confirmed) == 0 || len(confirmed) < s.min {
		for _, c := range confirmed {
			ctx.DocumentMatchPool.Put(c)
		}
		return nil, nil
	}

	var rv *search.DocumentMatch
	if s.retrieveScoreBreakdown {
		rv = s.scorer.ScoreAndExplBreakdown(ctx, confirmed, confirmedIdxs, s.originalPos, s.numSearchers)
	} else {
		rv = s.scorer.Score(ctx, confirmed, len(confirmed), s.numSearchers)
	}
	for _, c := range confirmed {
		if c != rv {
			ctx.DocumentMatchPool.Put(c)
		}
	}
	return rv, nil
}

func (s *DisjunctionSliceSearcher) Count() uint64 {
	// for now return a worst case
	var sum uint64
	for _, searcher := range s.searchers {
		sum += searcher.Count()
	}
	return sum
}

func (s *DisjunctionSliceSearcher) Close() (rv error) {
	for _, searcher := range s.searchers {
		err := searcher.Close()
		if err != nil && rv == nil {
			rv = err
		}
	}
	return rv
}

func (s *DisjunctionSliceSearcher) Min() int {
	return s.min
}

func (s *DisjunctionSliceSearcher) DocumentMatchPoolSize() int {
	rv := len(s.currs)
	for _, s := range s.searchers {
		rv += s.DocumentMatchPoolSize()
	}
	return rv
}

// a disjunction searcher implements the index.Optimizable interface
// but only activates on an edge case where the disjunction is a
// wrapper around a single Optimizable child searcher
func (s *DisjunctionSliceSearcher) Optimize(kind string, octx index.OptimizableContext) (
	index.OptimizableContext, error,
) {
	if len(s.searchers) == 1 {
		o, ok := s.searchers[0].(index.Optimizable)
		if ok {
			return o.Optimize(kind, octx)
		}
	}

	return nil, nil
}
