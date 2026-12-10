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

type spySearcher struct {
	ids          []uint64
	pos          int
	nextCalls    int
	advanceCalls int
}

func (s *spySearcher) Next(ctx *search.SearchContext) (*search.DocumentMatch, error) {
	s.nextCalls++
	if s.pos >= len(s.ids) {
		return nil, nil
	}
	dm := ctx.DocumentMatchPool.Get()
	dm.IndexInternalID = index.NewIndexInternalID(dm.IndexInternalID, s.ids[s.pos])
	dm.Score = 1.0
	s.pos++
	return dm, nil
}

func (s *spySearcher) Advance(ctx *search.SearchContext, id index.IndexInternalID) (*search.DocumentMatch, error) {
	s.advanceCalls++
	target := id.Value()
	if s.pos > 0 && s.pos <= len(s.ids) && s.ids[s.pos-1] >= target {
		s.pos = 0
	}
	for s.pos < len(s.ids) && s.ids[s.pos] < target {
		s.pos++
	}
	if s.pos >= len(s.ids) {
		return nil, nil
	}
	dm := ctx.DocumentMatchPool.Get()
	dm.IndexInternalID = index.NewIndexInternalID(dm.IndexInternalID, s.ids[s.pos])
	dm.Score = 1.0
	s.pos++
	return dm, nil
}

func (s *spySearcher) Close() error               { return nil }
func (s *spySearcher) Weight() float64            { return 1.0 }
func (s *spySearcher) SetQueryNorm(float64)       {}
func (s *spySearcher) Count() uint64              { return uint64(len(s.ids)) }
func (s *spySearcher) Min() int                   { return 0 }
func (s *spySearcher) Size() int                  { return 64 }
func (s *spySearcher) DocumentMatchPoolSize() int { return 1 }

func TestConjunctionLeapfrogSkipsNonDriverNext(t *testing.T) {
	driver := &spySearcher{ids: []uint64{100, 500, 900}}
	dense := &spySearcher{ids: []uint64{1, 2, 100, 101, 102, 500, 501, 900, 901}}

	conj, err := NewConjunctionSearcher(context.Background(), nil,
		[]search.Searcher{dense, driver}, search.SearcherOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer conj.Close()

	sctx := &search.SearchContext{
		DocumentMatchPool: search.NewDocumentMatchPool(conj.DocumentMatchPoolSize()+2, 0),
	}
	var got []uint64
	for dm, err := conj.Next(sctx); dm != nil || err != nil; dm, err = conj.Next(sctx) {
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, dm.IndexInternalID.Value())
		sctx.DocumentMatchPool.Put(dm)
	}
	if len(got) != 3 || got[0] != 100 || got[1] != 500 || got[2] != 900 {
		t.Fatalf("got %v, want [100 500 900]", got)
	}
	if dense.nextCalls != 0 {
		t.Fatalf("expected 0 Next calls on non-driver child, got %d", dense.nextCalls)
	}
	if dense.advanceCalls != 3 {
		t.Fatalf("expected 3 Advance calls on non-driver child, got %d", dense.advanceCalls)
	}
}

func TestConjunctionEmptyDriverTouchesNoOtherChildren(t *testing.T) {
	empty := &spySearcher{}
	dense := &spySearcher{ids: []uint64{1, 2, 3}}

	conj, err := NewConjunctionSearcher(context.Background(), nil,
		[]search.Searcher{dense, empty}, search.SearcherOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer conj.Close()

	sctx := &search.SearchContext{
		DocumentMatchPool: search.NewDocumentMatchPool(conj.DocumentMatchPoolSize()+2, 0),
	}
	dm, err := conj.Next(sctx)
	if err != nil || dm != nil {
		t.Fatalf("expected nil, nil; got %v, %v", dm, err)
	}
	if dense.nextCalls != 0 || dense.advanceCalls != 0 {
		t.Fatalf("expected untouched sibling, got next=%d advance=%d", dense.nextCalls, dense.advanceCalls)
	}
}

func TestDisjunctionDirectAdvanceSkipsNext(t *testing.T) {
	for _, n := range []int{2, DisjunctionHeapTakeover + 2} {
		spies := make([]*spySearcher, n)
		children := make([]search.Searcher, n)
		for i := range spies {
			spies[i] = &spySearcher{ids: []uint64{1, 2, 100, 101, 500, 501}}
			children[i] = spies[i]
		}
		disj, err := NewDisjunctionSearcher(context.Background(), nil, children, 0, search.SearcherOptions{})
		if err != nil {
			t.Fatal(err)
		}
		sctx := &search.SearchContext{
			DocumentMatchPool: search.NewDocumentMatchPool(disj.DocumentMatchPoolSize()+2, 0),
		}
		dm, err := disj.Advance(sctx, index.NewIndexInternalID(nil, 100))
		if err != nil || dm == nil || dm.IndexInternalID.Value() != 100 {
			t.Fatalf("n=%d Advance(100) got %v, %v", n, dm, err)
		}
		sctx.DocumentMatchPool.Put(dm)

		dm, err = disj.Advance(sctx, index.NewIndexInternalID(nil, 500))
		if err != nil || dm == nil || dm.IndexInternalID.Value() != 500 {
			t.Fatalf("n=%d Advance(500) got %v, %v", n, dm, err)
		}
		sctx.DocumentMatchPool.Put(dm)
		_ = disj.Close()

		for i, sp := range spies {
			if sp.nextCalls != 0 {
				t.Fatalf("n=%d child %d had %d Next calls, want 0", n, i, sp.nextCalls)
			}
		}
	}
}

func TestBooleanSearcherDirectAdvanceInit(t *testing.T) {
	must := &spySearcher{ids: []uint64{200}}
	should := &spySearcher{ids: []uint64{1, 2, 200}}
	mustNot := &spySearcher{ids: []uint64{1, 2, 300}}

	bs, err := NewBooleanSearcher(context.Background(), nil, must, should, mustNot, search.SearcherOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer bs.Close()

	sctx := &search.SearchContext{
		DocumentMatchPool: search.NewDocumentMatchPool(bs.DocumentMatchPoolSize()+2, 0),
	}
	dm, err := bs.Next(sctx)
	if err != nil || dm == nil || dm.IndexInternalID.Value() != 200 {
		t.Fatalf("got %v, %v; want 200", dm, err)
	}
	sctx.DocumentMatchPool.Put(dm)
	if should.nextCalls != 0 || mustNot.nextCalls != 0 {
		t.Fatalf("expected 0 Next calls on should/mustNot, got should=%d mustNot=%d",
			should.nextCalls, mustNot.nextCalls)
	}
}
