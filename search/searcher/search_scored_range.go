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

var reflectStaticSizeScoredRangeSearcher int

func init() {
	var s scoredRangeSearcher
	reflectStaticSizeScoredRangeSearcher = int(reflect.TypeOf(s).Size())
}

// scoredRangeSearcher executes a scored disjunction over a set of terms in one
// field (such as a numeric or date range) using a search.ScoredTermSetReader.
// It produces the same documents, scores, explanations, counts, weights, and
// term-vector locations as a DisjunctionSearcher over one TermSearcher per
// term, without opening a TermFieldReader per term or maintaining a heap of
// lagging term iterators.
type lazyScoredTermSetReader interface {
	NextDocID(dst index.IndexInternalID) (index.IndexInternalID, bool, error)
	AdvanceDocID(id index.IndexInternalID, dst index.IndexInternalID) (index.IndexInternalID, bool, error)
	DecodeCurrent(dst []search.ScoredTermMatch) ([]search.ScoredTermMatch, error)
}

type scoredRangeSearcher struct {
	reader      search.ScoredTermSetReader
	lazyReader  lazyScoredTermSetReader
	termScorers []*scorer.TermQueryScorer
	disjScorer  *scorer.DisjunctionQueryScorer
	totalCount  uint64
	queryNorm   float64

	// When len(terms) <= DisjunctionHeapTakeover, DisjunctionSliceSearcher
	// sorts its child searchers by Count() ascending before summing weights
	// and combining multi-term matches. Recording that order preserves exact
	// floating-point summation and explanation ordering.
	weightOrder []int
	termRank    []int

	matchBuf []search.ScoredTermMatch
	matching []*search.DocumentMatch
}

type termCountOrder struct {
	order  []int
	counts []uint64
}

func (t termCountOrder) Len() int           { return len(t.order) }
func (t termCountOrder) Less(i, j int) bool { return t.counts[t.order[i]] < t.counts[t.order[j]] }
func (t termCountOrder) Swap(i, j int)      { t.order[i], t.order[j] = t.order[j], t.order[i] }

func newScoredRangeSearcher(ctx context.Context, indexReader index.IndexReader,
	reader search.ScoredTermSetReader, terms [][]byte, field string, boost float64,
	options search.SearcherOptions) (*scoredRangeSearcher, error) {
	if err := search.RecordTermSearcher(ctx); err != nil {
		return nil, err
	}

	var docTotal uint64
	var avgDocLength float64
	var err error
	var similarityModel string
	if ctx != nil {
		if cb, ok := ctx.Value(search.GetScoringModelCallbackKey).(search.GetScoringModelCallbackFn); ok {
			similarityModel = cb()
		}
	}
	switch similarityModel {
	case index.BM25Scoring:
		docTotal, avgDocLength, err = bm25ScoreMetrics(ctx, field, indexReader)
	case index.TFIDFScoring:
		fallthrough
	default:
		docTotal, err = tfIDFScoreMetrics(indexReader)
	}
	if err != nil {
		return nil, err
	}

	termCounts := reader.TermCounts()
	termScorers := make([]*scorer.TermQueryScorer, len(terms))
	var totalCount uint64
	for i, term := range terms {
		tc := termCounts[i]
		totalCount += tc
		termScorers[i] = scorer.NewTermQueryScorer(term, field, boost, docTotal, tc, avgDocLength, options)
	}

	var weightOrder []int
	var termRank []int
	if len(terms) <= DisjunctionHeapTakeover {
		weightOrder = make([]int, len(terms))
		for i := range weightOrder {
			weightOrder[i] = i
		}
		sort.Sort(termCountOrder{order: weightOrder, counts: termCounts})
		if !reader.Disjoint() {
			termRank = make([]int, len(terms))
			for rank, idx := range weightOrder {
				termRank[idx] = rank
			}
		}
	}

	maxMatch := 1
	if !reader.Disjoint() {
		maxMatch = len(terms)
	}

	lazyReader, _ := reader.(lazyScoredTermSetReader)
	rv := &scoredRangeSearcher{
		reader:      reader,
		lazyReader:  lazyReader,
		termScorers: termScorers,
		disjScorer:  scorer.NewDisjunctionQueryScorer(options),
		totalCount:  totalCount,
		weightOrder: weightOrder,
		termRank:    termRank,
		matchBuf:    make([]search.ScoredTermMatch, 0, maxMatch),
		matching:    make([]*search.DocumentMatch, maxMatch),
	}
	rv.computeQueryNorm()
	return rv, nil
}

func (s *scoredRangeSearcher) computeQueryNorm() {
	sumOfSquaredWeights := s.Weight()
	s.queryNorm = 1.0 / math.Sqrt(sumOfSquaredWeights)
	s.SetQueryNorm(s.queryNorm)
}

func (s *scoredRangeSearcher) Weight() float64 {
	var rv float64
	if s.weightOrder != nil {
		for _, idx := range s.weightOrder {
			// Explicit float64() prevents FMA fusion with the inlined sum*sum
			// inside TermQueryScorer.Weight(), matching interface-dispatched
			// DisjunctionSearcher.Weight() bit-for-bit on arm64/ppc64.
			rv += float64(s.termScorers[idx].Weight())
		}
		return rv
	}
	for _, ts := range s.termScorers {
		rv += float64(ts.Weight())
	}
	return rv
}

func (s *scoredRangeSearcher) SetQueryNorm(qnorm float64) {
	s.queryNorm = qnorm
	for _, ts := range s.termScorers {
		ts.SetQueryNorm(qnorm)
	}
}

func (s *scoredRangeSearcher) Count() uint64 {
	return s.totalCount
}

func (s *scoredRangeSearcher) Min() int {
	return 0
}

func (s *scoredRangeSearcher) DocumentMatchPoolSize() int {
	return len(s.matching)
}

func (s *scoredRangeSearcher) Size() int {
	sz := reflectStaticSizeScoredRangeSearcher + size.SizeOfPtr +
		s.reader.Size() +
		s.disjScorer.Size() +
		len(s.termScorers)*size.SizeOfPtr +
		len(s.weightOrder)*size.SizeOfInt +
		len(s.termRank)*size.SizeOfInt +
		len(s.matching)*size.SizeOfPtr
	for _, ts := range s.termScorers {
		sz += ts.Size()
	}
	for i := range s.matchBuf {
		sz += s.matchBuf[i].Doc.Size()
	}
	return sz
}

func (s *scoredRangeSearcher) scoreMatches(ctx *search.SearchContext,
	matches []search.ScoredTermMatch) *search.DocumentMatch {
	if len(matches) == 1 {
		m := &matches[0]
		s.matching[0] = s.termScorers[m.TermIdx].Score(ctx, &m.Doc)
		return s.disjScorer.Score(ctx, s.matching[:1], 1, len(s.termScorers))
	}

	if s.termRank != nil {
		// Insertion sort tiny multi-term match slice by DisjunctionSliceSearcher order.
		for i := 1; i < len(matches); i++ {
			cur := matches[i]
			curRank := s.termRank[cur.TermIdx]
			j := i - 1
			for j >= 0 && s.termRank[matches[j].TermIdx] > curRank {
				matches[j+1] = matches[j]
				j--
			}
			matches[j+1] = cur
		}
	}

	matching := s.matching[:0]
	for i := range matches {
		m := &matches[i]
		matching = append(matching, s.termScorers[m.TermIdx].Score(ctx, &m.Doc))
	}
	rv := s.disjScorer.Score(ctx, matching, len(matching), len(s.termScorers))
	for i := 1; i < len(matching); i++ {
		ctx.DocumentMatchPool.Put(matching[i])
	}
	return rv
}

func (s *scoredRangeSearcher) Next(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	matches, err := s.reader.Next(s.matchBuf)
	if err != nil || len(matches) == 0 {
		return nil, err
	}
	s.matchBuf = matches
	return s.scoreMatches(ctx, matches), nil
}

func (s *scoredRangeSearcher) Advance(ctx *search.SearchContext,
	ID index.IndexInternalID) (*search.DocumentMatch, error) {
	matches, err := s.reader.Advance(ID, s.matchBuf)
	if err != nil || len(matches) == 0 {
		return nil, err
	}
	s.matchBuf = matches
	return s.scoreMatches(ctx, matches), nil
}

func (s *scoredRangeSearcher) NextDocID(_ *search.SearchContext, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	if s.lazyReader != nil {
		return s.lazyReader.NextDocID(dst)
	}
	matches, err := s.reader.Next(s.matchBuf)
	if err != nil || len(matches) == 0 {
		s.matchBuf = s.matchBuf[:0]
		return nil, false, err
	}
	s.matchBuf = matches
	return index.NewIndexInternalIDFrom(dst, matches[0].Doc.ID), true, nil
}

func (s *scoredRangeSearcher) AdvanceDocID(_ *search.SearchContext, ID index.IndexInternalID, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	if s.lazyReader != nil {
		return s.lazyReader.AdvanceDocID(ID, dst)
	}
	matches, err := s.reader.Advance(ID, s.matchBuf)
	if err != nil || len(matches) == 0 {
		s.matchBuf = s.matchBuf[:0]
		return nil, false, err
	}
	s.matchBuf = matches
	return index.NewIndexInternalIDFrom(dst, matches[0].Doc.ID), true, nil
}

func (s *scoredRangeSearcher) ConfirmCurrent(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	if s.lazyReader != nil {
		matches, err := s.lazyReader.DecodeCurrent(s.matchBuf)
		if err != nil || len(matches) == 0 {
			return nil, err
		}
		s.matchBuf = matches
		return s.scoreMatches(ctx, matches), nil
	}
	if len(s.matchBuf) == 0 {
		return nil, nil
	}
	return s.scoreMatches(ctx, s.matchBuf), nil
}

func (s *scoredRangeSearcher) Close() error {
	return s.reader.Close()
}
