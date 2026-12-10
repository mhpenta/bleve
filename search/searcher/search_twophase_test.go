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
	"testing"

	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

// countingTwoPhaseSearcher verifies that ConjunctionSearcher and DisjunctionSliceSearcher
// only call ConfirmCurrent on aligned candidate IDs and correctly handle secondary rejection.
type countingTwoPhaseSearcher struct {
	ids       []uint64
	rejectSet map[uint64]bool
	pos       int
	currID    uint64
	hasCurr   bool
	confirms  int
	advances  int
}

func (s *countingTwoPhaseSearcher) Size() int               { return 0 }
func (s *countingTwoPhaseSearcher) Count() uint64           { return uint64(len(s.ids)) }
func (s *countingTwoPhaseSearcher) Weight() float64         { return 1.0 }
func (s *countingTwoPhaseSearcher) SetQueryNorm(float64)    {}
func (s *countingTwoPhaseSearcher) Min() int                { return 0 }
func (s *countingTwoPhaseSearcher) Close() error            { return nil }
func (s *countingTwoPhaseSearcher) DocumentMatchPoolSize() int { return 1 }

func (s *countingTwoPhaseSearcher) Next(ctx *search.SearchContext) (*search.DocumentMatch, error) {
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

func (s *countingTwoPhaseSearcher) Advance(ctx *search.SearchContext, id index.IndexInternalID) (*search.DocumentMatch, error) {
	_, ok, err := s.AdvanceDocID(ctx, id, nil)
	if err != nil || !ok {
		return nil, err
	}
	dm, err := s.ConfirmCurrent(ctx)
	if err != nil || dm != nil {
		return dm, err
	}
	return s.Next(ctx)
}

func (s *countingTwoPhaseSearcher) NextDocID(_ *search.SearchContext, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	if s.pos >= len(s.ids) {
		s.hasCurr = false
		return nil, false, nil
	}
	s.currID = s.ids[s.pos]
	s.pos++
	s.hasCurr = true
	return index.NewIndexInternalID(dst, s.currID), true, nil
}

func (s *countingTwoPhaseSearcher) AdvanceDocID(_ *search.SearchContext, id index.IndexInternalID, dst index.IndexInternalID) (index.IndexInternalID, bool, error) {
	s.advances++
	target := id.Value()
	for s.pos < len(s.ids) && s.ids[s.pos] < target {
		s.pos++
	}
	return s.NextDocID(nil, dst)
}

func (s *countingTwoPhaseSearcher) ConfirmCurrent(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	if !s.hasCurr {
		return nil, nil
	}
	s.hasCurr = false
	s.confirms++
	if s.rejectSet[s.currID] {
		return nil, nil
	}
	dm := ctx.DocumentMatchPool.Get()
	dm.IndexInternalID = index.NewIndexInternalID(dm.IndexInternalID, s.currID)
	dm.Score = 1.0
	return dm, nil
}

func TestTwoPhaseConjunctionAndDisjunctionDeferredConfirm(t *testing.T) {
	// Driver A has sparse matches; B is a disjunction of two two-phase children
	// with many non-matching docs and secondary rejections (simulating intervals).
	a := &countingTwoPhaseSearcher{ids: []uint64{10, 50, 100, 200}}
	b1 := &countingTwoPhaseSearcher{
		ids:       []uint64{1, 2, 3, 10, 20, 30, 50, 60, 100, 150, 200},
		rejectSet: map[uint64]bool{50: true, 100: true},
	}
	b2 := &countingTwoPhaseSearcher{
		ids:       []uint64{5, 15, 25, 50, 75, 100, 175},
		rejectSet: map[uint64]bool{50: true},
	}

	opts := search.SearcherOptions{}
	disj, err := NewDisjunctionSearcher(context.Background(), nil, []search.Searcher{b1, b2}, 1, opts)
	if err != nil {
		t.Fatal(err)
	}
	conj, err := NewConjunctionSearcher(context.Background(), nil, []search.Searcher{a, disj}, opts)
	if err != nil {
		t.Fatal(err)
	}

	sctx := &search.SearchContext{
		DocumentMatchPool: search.NewDocumentMatchPool(conj.DocumentMatchPoolSize()+4, 1),
	}

	var got []uint64
	for {
		dm, err := conj.Next(sctx)
		if err != nil {
			t.Fatal(err)
		}
		if dm == nil {
			break
		}
		got = append(got, dm.IndexInternalID.Value())
		sctx.DocumentMatchPool.Put(dm)
	}

	// 10 accepted by b1; 50 rejected by both b1 & b2; 100 rejected by b1 but accepted by b2; 200 accepted by b1.
	want := []uint64{10, 100, 200}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %v, want %v", got, want)
		}
	}

	// ConfirmCurrent must ONLY have been called on the 4 aligned IDs (10, 50, 100, 200),
	// never on the unaligned docs (1, 2, 3, 5, 15, 20, 25, 30, 60, 75, 150, 175).
	if a.confirms != 4 {
		t.Fatalf("expected a.confirms=4, got %d", a.confirms)
	}
	if b1.confirms != 4 {
		t.Fatalf("expected b1.confirms=4 (only aligned candidates), got %d", b1.confirms)
	}
	if b2.confirms != 2 {
		t.Fatalf("expected b2.confirms=2 (only aligned 50 and 100), got %d", b2.confirms)
	}
}
