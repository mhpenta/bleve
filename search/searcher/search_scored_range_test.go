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
	"fmt"
	"math"
	"reflect"
	"strconv"
	"sync"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

type scoredHitRecord struct {
	id        string
	scoreBits uint64
	expl      string
	locs      search.FieldTermLocationMap
}

func collectScoredHits(t *testing.T, s search.Searcher, r index.IndexReader) []scoredHitRecord {
	t.Helper()
	defer s.Close()
	ctx := &search.SearchContext{
		DocumentMatchPool: search.NewDocumentMatchPool(s.DocumentMatchPoolSize()+2, 0),
	}
	var out []scoredHitRecord
	for dm, err := s.Next(ctx); dm != nil || err != nil; dm, err = s.Next(ctx) {
		if err != nil {
			t.Fatal(err)
		}
		dm.Complete(nil)
		id, err := r.ExternalID(dm.IndexInternalID)
		if err != nil {
			t.Fatal(err)
		}
		expl := ""
		if dm.Expl != nil {
			expl = dm.Expl.String()
		}
		out = append(out, scoredHitRecord{
			id:        id,
			scoreBits: math.Float64bits(dm.Score),
			expl:      expl,
			locs:      dm.Locations,
		})
		ctx.DocumentMatchPool.Put(dm)
	}
	return out
}

func buildScoredRangeTestIndex(t *testing.T, multiValued bool) index.Index {
	t.Helper()
	idx, err := scorch.NewScorch(scorch.Name, map[string]interface{}{"path": t.TempDir()},
		index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = idx.Open(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = idx.Close() })

	// Create 4 segments with overlapping values, deletions, and a tag field for conjunction tests.
	docNum := 0
	for seg := 0; seg < 4; seg++ {
		batch := index.NewBatch()
		for i := 0; i < 40; i++ {
			id := fmt.Sprintf("d%03d", docNum)
			doc := document.NewDocument(id)
			val := float64(seg*10 + (i % 25))
			doc.AddField(document.NewNumericFieldWithIndexingOptions("n", nil, val, index.IndexField|index.IncludeTermVectors))
			if multiValued && i%3 == 0 {
				doc.AddField(document.NewNumericFieldWithIndexingOptions("n", []uint64{1}, val+7, index.IndexField|index.IncludeTermVectors))
			}
			if docNum%4 == 0 {
				doc.AddField(document.NewTextField("tag", nil, []byte("keep")))
			}
			batch.Update(doc)
			docNum++
		}
		if seg > 0 {
			// Delete some docs from previous segments including all docs of a single value.
			batch.Delete(fmt.Sprintf("d%03d", seg*10+1))
			batch.Delete(fmt.Sprintf("d%03d", seg*10+5))
		}
		if err = idx.Batch(batch); err != nil {
			t.Fatal(err)
		}
	}
	return idx
}

func TestScoredRangeSearcherParity(t *testing.T) {
	bm25Ctx := context.WithValue(context.Background(),
		search.GetScoringModelCallbackKey,
		search.GetScoringModelCallbackFn(func() string { return index.BM25Scoring }))
	tfidfCtx := context.Background()

	ranges := [][2]float64{
		{0, 5},   // small term count (<= DisjunctionHeapTakeover)
		{3, 45},  // larger term count (> DisjunctionHeapTakeover)
		{10, 30}, // mid range
		{50, 60}, // high range
		{90, 99}, // empty range
	}

	for _, multi := range []bool{false, true} {
		idx := buildScoredRangeTestIndex(t, multi)
		reader, err := idx.Reader()
		if err != nil {
			t.Fatal(err)
		}
		defer reader.Close()

		for _, tc := range []struct {
			name string
			ctx  context.Context
		}{
			{"tfidf", tfidfCtx},
			{"bm25", bm25Ctx},
		} {
			for _, opts := range []search.SearcherOptions{
				{},
				{Explain: true},
				{IncludeTermVectors: true},
				{Explain: true, IncludeTermVectors: true},
			} {
				for _, rg := range ranges {
					min, max := rg[0], rg[1]
					inc := true

					// Optimized path (run twice to exercise both cache miss and cache hit)
					scorch.OptimizeScoredDisjunction = true
					for pass := 0; pass < 2; pass++ {
						gotS, err := NewNumericRangeSearcher(tc.ctx, reader, &min, &max, &inc, &inc, "n", 1.5, opts)
						if err != nil {
							t.Fatal(err)
						}
						gotCount := gotS.Count()
						gotWeight := gotS.Weight()
						gotHits := collectScoredHits(t, gotS, reader)

						// Reference path (disjunction over term searchers)
						scorch.OptimizeScoredDisjunction = false
						wantS, err := NewNumericRangeSearcher(tc.ctx, reader, &min, &max, &inc, &inc, "n", 1.5, opts)
						scorch.OptimizeScoredDisjunction = true
						if err != nil {
							t.Fatal(err)
						}
						wantCount := wantS.Count()
						wantWeight := wantS.Weight()
						wantHits := collectScoredHits(t, wantS, reader)

						if gotCount != wantCount {
							t.Fatalf("multi=%v %s opts=%+v [%v,%v] pass=%d: count %d != %d",
								multi, tc.name, opts, min, max, pass, gotCount, wantCount)
						}
						if math.Float64bits(gotWeight) != math.Float64bits(wantWeight) {
							t.Fatalf("multi=%v %s opts=%+v [%v,%v] pass=%d: weight %x != %x",
								multi, tc.name, opts, min, max, pass,
								math.Float64bits(gotWeight), math.Float64bits(wantWeight))
						}
						if len(gotHits) != len(wantHits) {
							t.Fatalf("multi=%v %s opts=%+v [%v,%v] pass=%d: len %d != %d",
								multi, tc.name, opts, min, max, pass, len(gotHits), len(wantHits))
						}
						for i := range gotHits {
							if gotHits[i].id != wantHits[i].id {
								t.Fatalf("multi=%v %s [%v,%v] hit %d id %s != %s",
									multi, tc.name, min, max, i, gotHits[i].id, wantHits[i].id)
							}
							if !multi {
								if gotHits[i].scoreBits != wantHits[i].scoreBits {
									t.Fatalf("multi=%v %s opts=%+v [%v,%v] hit %d (%s) score %x != %x",
										multi, tc.name, opts, min, max, i, gotHits[i].id,
										gotHits[i].scoreBits, wantHits[i].scoreBits)
								}
								if gotHits[i].expl != wantHits[i].expl {
									t.Fatalf("multi=%v %s opts=%+v [%v,%v] hit %d (%s) expl:\n%s\nwant:\n%s",
										multi, tc.name, opts, min, max, i, gotHits[i].id,
										gotHits[i].expl, wantHits[i].expl)
								}
							} else {
								// For multi-valued fields with >DisjunctionHeapTakeover terms,
								// heap pop order of equal-ID terms can differ by <= 1 ULP.
								gScore := math.Float64frombits(gotHits[i].scoreBits)
								wScore := math.Float64frombits(wantHits[i].scoreBits)
								if math.Abs(gScore-wScore) > 1e-12*math.Max(1, math.Abs(wScore)) {
									t.Fatalf("multi=%v %s opts=%+v [%v,%v] hit %d (%s) score %.17g != %.17g",
										multi, tc.name, opts, min, max, i, gotHits[i].id, gScore, wScore)
								}
							}
							if !reflect.DeepEqual(gotHits[i].locs, wantHits[i].locs) {
								t.Fatalf("multi=%v %s opts=%+v [%v,%v] hit %d (%s) locs mismatch",
									multi, tc.name, opts, min, max, i, gotHits[i].id)
							}
						}
					}
				}
			}
		}
	}
}

func TestScoredRangeSearcherConjunctionAndAdvance(t *testing.T) {
	idx := buildScoredRangeTestIndex(t, false)
	reader, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()

	min, max, inc := 2.0, 40.0, true
	ctx := context.WithValue(context.Background(),
		search.GetScoringModelCallbackKey,
		search.GetScoringModelCallbackFn(func() string { return index.BM25Scoring }))
	opts := search.SearcherOptions{Explain: true}

	runConj := func(optimize bool) []scoredHitRecord {
		scorch.OptimizeScoredDisjunction = optimize
		defer func() { scorch.OptimizeScoredDisjunction = true }()
		rangeS, err := NewNumericRangeSearcher(ctx, reader, &min, &max, &inc, &inc, "n", 1.0, opts)
		if err != nil {
			t.Fatal(err)
		}
		tagS, err := NewTermSearcher(ctx, reader, "keep", "tag", 1.0, opts)
		if err != nil {
			_ = rangeS.Close()
			t.Fatal(err)
		}
		conj, err := NewConjunctionSearcher(ctx, reader, []search.Searcher{tagS, rangeS}, opts)
		if err != nil {
			_ = rangeS.Close()
			_ = tagS.Close()
			t.Fatal(err)
		}
		return collectScoredHits(t, conj, reader)
	}

	got := runConj(true)
	want := runConj(false)
	if len(got) == 0 {
		t.Fatal("expected non-empty conjunction hits")
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("conjunction hits mismatch: got %d, want %d", len(got), len(want))
	}

	// Test direct Advance forward, to current doc, backward, and after exhaustion.
	s, err := NewNumericRangeSearcher(ctx, reader, &min, &max, &inc, &inc, "n", 1.0, search.SearcherOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if _, ok := s.(*scoredRangeSearcher); !ok {
		t.Fatalf("expected *scoredRangeSearcher, got %T", s)
	}
	sctx := &search.SearchContext{
		DocumentMatchPool: search.NewDocumentMatchPool(s.DocumentMatchPoolSize()+4, 0),
	}

	var allIDs []index.IndexInternalID
	var allScores []uint64
	for dm, err := s.Next(sctx); dm != nil || err != nil; dm, err = s.Next(sctx) {
		if err != nil {
			t.Fatal(err)
		}
		allIDs = append(allIDs, append(index.IndexInternalID(nil), dm.IndexInternalID...))
		allScores = append(allScores, math.Float64bits(dm.Score))
		sctx.DocumentMatchPool.Put(dm)
	}
	if len(allIDs) < 20 {
		t.Fatalf("expected >= 20 hits, got %d", len(allIDs))
	}

	// Seek backwards after exhaustion to index 10, then forward to 15, then backwards to 3, then same doc 3.
	for _, targetIdx := range []int{10, 15, 3, 3, len(allIDs) - 1, 0} {
		dm, err := s.Advance(sctx, allIDs[targetIdx])
		if err != nil {
			t.Fatalf("Advance(%d) err: %v", targetIdx, err)
		}
		if dm == nil || !dm.IndexInternalID.Equals(allIDs[targetIdx]) ||
			math.Float64bits(dm.Score) != allScores[targetIdx] {
			t.Fatalf("Advance(%d) got %v, want ID %x score %x",
				targetIdx, dm, allIDs[targetIdx], allScores[targetIdx])
		}
		sctx.DocumentMatchPool.Put(dm)
	}
}

func TestScoredRangeSearcherConcurrentAndDeleted(t *testing.T) {
	idx := buildScoredRangeTestIndex(t, false)
	reader, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()

	min, max, inc := 0.0, 45.0, true
	ctx := context.Background()
	opts := search.SearcherOptions{}

	scorch.OptimizeScoredDisjunction = false
	wantS, err := NewNumericRangeSearcher(ctx, reader, &min, &max, &inc, &inc, "n", 1.0, opts)
	scorch.OptimizeScoredDisjunction = true
	if err != nil {
		t.Fatal(err)
	}
	want := collectScoredHits(t, wantS, reader)

	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for k := 0; k < 5; k++ {
				s, err := NewNumericRangeSearcher(ctx, reader, &min, &max, &inc, &inc, "n", 1.0, opts)
				if err != nil {
					errs <- err
					return
				}
				got := collectScoredHits(t, s, reader)
				if !reflect.DeepEqual(got, want) {
					errs <- fmt.Errorf("concurrent hit mismatch: got %d, want %d", len(got), len(want))
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}

	// All matching docs deleted: terms exist in FST, live count is 0.
	idxDel, err := scorch.NewScorch(scorch.Name, map[string]interface{}{"path": t.TempDir()},
		index.NewAnalysisQueue(1))
	if err != nil {
		t.Fatal(err)
	}
	if err = idxDel.Open(); err != nil {
		t.Fatal(err)
	}
	defer idxDel.Close()

	b1 := index.NewBatch()
	for i := 0; i < 5; i++ {
		doc := document.NewDocument(strconv.Itoa(i))
		doc.AddField(document.NewNumericField("n", nil, float64(i)))
		b1.Update(doc)
	}
	if err = idxDel.Batch(b1); err != nil {
		t.Fatal(err)
	}
	b2 := index.NewBatch()
	for i := 0; i < 5; i++ {
		b2.Delete(strconv.Itoa(i))
	}
	if err = idxDel.Batch(b2); err != nil {
		t.Fatal(err)
	}
	rDel, err := idxDel.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer rDel.Close()

	lo, hi := 0.0, 5.0
	s, err := NewNumericRangeSearcher(ctx, rDel, &lo, &hi, &inc, &inc, "n", 1.0, opts)
	if err != nil {
		t.Fatal(err)
	}
	if hits := collectScoredHits(t, s, rDel); len(hits) != 0 {
		t.Fatalf("expected 0 hits when all docs deleted, got %d", len(hits))
	}
}
