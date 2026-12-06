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

package query

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"strconv"
	"testing"

	"github.com/blevesearch/bleve/v2/document"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/mapping"
	"github.com/blevesearch/bleve/v2/numeric"
	"github.com/blevesearch/bleve/v2/search"
	"github.com/blevesearch/bleve/v2/search/searcher"
	index "github.com/blevesearch/bleve_index_api"
)

var exactValueEdges = []int64{math.MinInt64, math.MinInt64 + 1, -1, 0, 1,
	math.MaxInt64 - 1, math.MaxInt64}

// exactValuesIndex indexes, over several batches (segments), documents with
// one or two values in "n" (so postings lists overlap) and one in "m". Later
// batches update and delete earlier documents.
func exactValuesIndex(t *testing.T, rng *rand.Rand) (index.Index, []int64) {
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

	vals := append([]int64(nil), exactValueEdges...)
	for len(vals) < 40 {
		vals = append(vals, rng.Int63n(2000)-1000)
	}
	docID := 0
	for s := 0; s < 2+rng.Intn(5); s++ {
		batch := index.NewBatch()
		for i := 0; i < 1+rng.Intn(60); i++ {
			id := strconv.Itoa(docID)
			if docID > 0 && rng.Intn(8) == 0 {
				id = strconv.Itoa(rng.Intn(docID)) // an update
			} else {
				docID++
			}
			doc := document.NewDocument(id)
			for k := 0; k < 1+rng.Intn(2); k++ {
				v := vals[rng.Intn(len(vals))]
				doc.AddField(document.NewNumericField("n", nil, numeric.Int64ToFloat64(v)))
			}
			doc.AddField(document.NewNumericField("m", nil, numeric.Int64ToFloat64(vals[rng.Intn(len(vals))])))
			batch.Update(doc)
		}
		if s > 0 && rng.Intn(2) == 0 {
			batch.Delete(strconv.Itoa(rng.Intn(docID)))
		}
		if err = idx.Batch(batch); err != nil {
			t.Fatal(err)
		}
	}
	return idx, vals
}

func exactValueQuery(field string, vals ...float64) *DisjunctionQuery {
	qs := make([]Query, 0, len(vals))
	yes := true
	for _, v := range vals {
		v := v
		q := NewNumericRangeInclusiveQuery(&v, &v, &yes, &yes)
		q.SetField(field)
		qs = append(qs, q)
	}
	d := NewDisjunctionQuery(qs)
	d.SetMin(1)
	return d
}

// clauseByClause builds the disjunction's searcher the way it was built
// before the direct union: one searcher per clause, then the disjunction
// searcher (which may apply the unadorned optimization).
func clauseByClause(ctx context.Context, q *DisjunctionQuery, r index.IndexReader,
	m mapping.IndexMapping, opts search.SearcherOptions) (search.Searcher, error) {
	ss := make([]search.Searcher, 0, len(q.Disjuncts))
	for _, d := range q.Disjuncts {
		s, err := d.Searcher(ctx, r, m, opts)
		if err != nil {
			for _, s := range ss {
				_ = s.Close()
			}
			return nil, err
		}
		ss = append(ss, s)
	}
	if len(ss) < 1 {
		return searcher.NewMatchNoneSearcher(r)
	}
	nctx := context.WithValue(ctx, search.IncludeScoreBreakdownKey, q.retrieveScoreBreakdown)
	return searcher.NewDisjunctionSearcher(nctx, r, ss, q.Min, opts)
}

func hitsAndScores(t *testing.T, s search.Searcher, r index.IndexReader) []string {
	t.Helper()
	defer func() { _ = s.Close() }()
	sctx := &search.SearchContext{DocumentMatchPool: search.NewDocumentMatchPool(s.DocumentMatchPoolSize(), 0)}
	var rv []string
	for dm, err := s.Next(sctx); dm != nil || err != nil; dm, err = s.Next(sctx) {
		if err != nil {
			t.Fatal(err)
		}
		id, err := r.ExternalID(dm.IndexInternalID)
		if err != nil {
			t.Fatal(err)
		}
		rv = append(rv, fmt.Sprintf("%s:%x", id, math.Float64bits(dm.Score)))
		sctx.DocumentMatchPool.Put(dm)
	}
	return rv
}

func termSearchersStarted(t *testing.T, idx index.Index) uint64 {
	t.Helper()
	v, ok := idx.(*scorch.Scorch).StatsMap()["TotTermSearchersStarted"].(uint64)
	if !ok {
		t.Fatal("no TotTermSearchersStarted stat")
	}
	return v
}

// TestDisjunctionExactNumericValues checks, on random indexes and value
// lists, that a disjunction of exact numeric values matches the same
// documents with the same scores as building it clause by clause, and that
// the scoreless one is built as one direct union.
func TestDisjunctionExactNumericValues(t *testing.T) {
	m := mapping.NewIndexMapping()
	ctx := context.Background()
	direct := 0
	for seed := int64(1); seed <= 40; seed++ {
		rng := rand.New(rand.NewSource(seed))
		idx, vals := exactValuesIndex(t, rng)
		r, err := idx.Reader()
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 25; i++ {
			var fvals []float64
			for k := 0; k < rng.Intn(20); k++ {
				switch rng.Intn(6) {
				case 0: // absent
					fvals = append(fvals, numeric.Int64ToFloat64(rng.Int63n(2000)+5000))
				case 1: // duplicate
					if len(fvals) > 0 {
						fvals = append(fvals, fvals[rng.Intn(len(fvals))])
						continue
					}
					fallthrough
				default:
					fvals = append(fvals, numeric.Int64ToFloat64(vals[rng.Intn(len(vals))]))
				}
			}
			field := "n"
			if rng.Intn(5) == 0 {
				field = "m"
			}
			q := exactValueQuery(field, fvals...)
			for _, score := range []string{"none", ""} {
				opts := search.SearcherOptions{Score: score}
				want, err := clauseByClause(ctx, q, r, m, opts)
				if err != nil {
					t.Fatal(err)
				}
				wantHits := hitsAndScores(t, want, r)

				started := termSearchersStarted(t, idx)
				got, err := q.Searcher(ctx, r, m, opts)
				if err != nil {
					t.Fatal(err)
				}
				n := termSearchersStarted(t, idx) - started
				gotHits := hitsAndScores(t, got, r)
				if !reflect.DeepEqual(gotHits, wantHits) {
					t.Fatalf("seed %d, %s %v score=%q: hits %v, clause by clause %v",
						seed, field, fvals, score, gotHits, wantHits)
				}
				if score == "none" && len(fvals) > 1 {
					if n != 1 {
						t.Fatalf("seed %d, %v: %d term searchers started, want 1 (direct union)",
							seed, fvals, n)
					}
					direct++
				}
			}
		}
		_ = r.Close()
	}
	t.Logf("%d scoreless lists built as a direct union", direct)
}

// TestDisjunctionExactNumericValuesFallbacks checks the cases the direct
// union must leave to the clause-by-clause path, and that they give the same
// hits, scores or error as before.
func TestDisjunctionExactNumericValuesFallbacks(t *testing.T) {
	m := mapping.NewIndexMapping()
	idx, vals := exactValuesIndex(t, rand.New(rand.NewSource(7)))
	r, err := idx.Reader()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	f := func(v int64) float64 { return numeric.Int64ToFloat64(v) }
	none := search.SearcherOptions{Score: "none"}
	bg := context.Background()
	yes, no := true, false
	lo, hi := f(vals[10]), f(vals[11])

	nonExact := func(mutate func(q *NumericRangeQuery)) *DisjunctionQuery {
		q := exactValueQuery("n", f(vals[8]), f(vals[9]), f(vals[10]))
		mutate(q.Disjuncts[1].(*NumericRangeQuery))
		return q
	}
	minTwo := exactValueQuery("n", f(vals[8]), f(vals[9]), f(vals[10]), f(vals[8]))
	minTwo.SetMin(2)
	breakdown := exactValueQuery("n", f(vals[8]), f(vals[9]))
	breakdown.retrieveScoreBreakdown = true
	mixedFields := exactValueQuery("n", f(vals[8]), f(vals[9]))
	mixedFields.Disjuncts[1].(*NumericRangeQuery).SetField("m")
	limitCtx := search.ContextWithTermSearchersCounter(
		context.WithValue(bg, search.MaxTermSearchersKey, 1))

	for _, tc := range []struct {
		name       string
		q          *DisjunctionQuery
		ctx        context.Context
		opts       search.SearcherOptions
		clauses    int // DisjunctionMaxClauseCount
		off        bool
		wantDirect bool
	}{
		{"eligible (control)", exactValueQuery("n", f(vals[8]), f(vals[9])), bg, none, 0, false, true},
		{"one value", exactValueQuery("n", f(vals[8])), bg, none, 0, false, false},
		{"scored", exactValueQuery("n", f(vals[8]), f(vals[9])), bg, search.SearcherOptions{}, 0, false, false},
		{"term vectors", exactValueQuery("n", f(vals[8]), f(vals[9])), bg, search.SearcherOptions{Score: "none", IncludeTermVectors: true}, 0, false, false},
		{"min 2", minTwo, bg, none, 0, false, false},
		{"score breakdown", breakdown, bg, none, 0, false, false},
		{"two fields", mixedFields, bg, none, 0, false, false},
		{"a range of two values", nonExact(func(q *NumericRangeQuery) { q.Min, q.Max = &lo, &hi }), bg, none, 0, false, false},
		{"exclusive max", nonExact(func(q *NumericRangeQuery) { q.InclusiveMax = &no }), bg, none, 0, false, false},
		{"default (exclusive) max", nonExact(func(q *NumericRangeQuery) { q.InclusiveMax = nil }), bg, none, 0, false, false},
		{"inclusive min unset", nonExact(func(q *NumericRangeQuery) { q.InclusiveMin = nil; q.InclusiveMax = &yes }), bg, none, 0, false, false},
		{"open max", nonExact(func(q *NumericRangeQuery) { q.Max = nil }), bg, none, 0, false, false},
		{"-0 to +0", exactValueQuery("n", math.Copysign(0, -1), 0), bg, none, 0, false, true},
		{"[-0, +0] in one clause", nonExact(func(q *NumericRangeQuery) {
			nz, pz := math.Copysign(0, -1), 0.0
			q.Min, q.Max = &nz, &pz
		}), bg, none, 0, false, false},
		{"term searcher limit", exactValueQuery("n", f(vals[0]), f(vals[1]), f(vals[2]), f(vals[3])), limitCtx, none, 0, false, false},
		{"too many clauses", exactValueQuery("n", f(vals[0]), f(vals[1]), f(vals[2]), f(vals[3])), bg, none, 3, false, false},
		{"optimization switched off", exactValueQuery("n", f(vals[8]), f(vals[9])), bg, none, 0, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			saved := searcher.DisjunctionMaxClauseCount
			searcher.DisjunctionMaxClauseCount = tc.clauses
			scorch.OptimizeDisjunctionUnadorned = !tc.off
			defer func() {
				searcher.DisjunctionMaxClauseCount = saved
				scorch.OptimizeDisjunctionUnadorned = true
			}()
			_, _, eligible := tc.q.exactNumericValues(m)

			// a fresh counter for each build
			ctx := tc.ctx
			if tc.ctx == limitCtx {
				ctx = search.ContextWithTermSearchersCounter(
					context.WithValue(bg, search.MaxTermSearchersKey, 1))
			}
			want, wantErr := clauseByClause(ctx, tc.q, r, m, tc.opts)
			var wantHits []string
			if wantErr == nil {
				wantHits = hitsAndScores(t, want, r)
			}

			if tc.ctx == limitCtx {
				ctx = search.ContextWithTermSearchersCounter(
					context.WithValue(bg, search.MaxTermSearchersKey, 1))
			}
			started := termSearchersStarted(t, idx)
			got, gotErr := tc.q.Searcher(ctx, r, m, tc.opts)
			n := termSearchersStarted(t, idx) - started
			if fmt.Sprint(gotErr) != fmt.Sprint(wantErr) {
				t.Fatalf("error %v, clause by clause %v", gotErr, wantErr)
			}
			if gotErr != nil {
				t.Logf("both: %v", gotErr)
				return
			}
			if gotHits := hitsAndScores(t, got, r); !reflect.DeepEqual(gotHits, wantHits) {
				t.Fatalf("hits %v, clause by clause %v", gotHits, wantHits)
			}
			if isDirect := n == 1 && eligible; isDirect != tc.wantDirect {
				t.Fatalf("direct union %v (%d term searchers, shape eligible %v), want %v",
					isDirect, n, eligible, tc.wantDirect)
			}
		})
	}
}
