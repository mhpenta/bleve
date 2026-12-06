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
	"bytes"
	"context"
	"slices"

	"github.com/blevesearch/bleve/v2/numeric"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

// NewNumericValuesUnionSearcher returns a searcher over the documents whose
// numeric field holds any of values (each a numeric.Float64ToInt64
// encoding), for a scoreless disjunction, min <= 1, of one exact-value
// numeric range per value: the shape of a `terms` filter over numeric IDs.
//
// Built clause by clause, each value is a range searcher that opens the
// field dictionary to check the value's term, and a term searcher that opens
// it again; the "disjunction:unadorned" optimization then ORs their bitmaps.
// This builds the same union directly: one dictionary, one postings lookup
// per value per segment, ORed in place.
//
// It returns nil, nil when that doesn't apply, and the caller builds the
// clauses as usual. It doesn't apply when the clauses' disjunction would not
// be optimized the same way, when the clause count exceeds
// DisjunctionMaxClauseCount, when a per-search term searcher limit is set
// (the clause-by-clause path counts one term searcher per value), or when the
// index can't build the union.
func NewNumericValuesUnionSearcher(ctx context.Context, indexReader index.IndexReader,
	values []int64, field string, min float64, options search.SearcherOptions) (
	search.Searcher, error) {
	if !unadornedDisjunctionApplies(ctx, len(values), min, options) ||
		tooManyClauses(len(values)) || termSearchersLimited(ctx) {
		return nil, nil
	}
	irr, ok := indexReader.(index.IndexReaderContains)
	if !ok {
		return nil, nil
	}

	terms := make([][]byte, 0, len(values))
	for _, v := range values {
		terms = append(terms, numeric.MustNewPrefixCodedInt64(v, 0))
	}
	slices.SortFunc(terms, bytes.Compare)
	terms = slices.CompactFunc(terms, bytes.Equal)

	// Byte costs are recorded as the clauses' numeric range searchers would
	// record them.
	nctx := ctx
	if nctx != nil {
		nctx = context.WithValue(nctx, search.QueryTypeKey, search.Numeric)
	}
	fieldDict, err := irr.FieldDictContains(field)
	if err != nil {
		return nil, err
	}
	var unadorned index.TermFieldReader
	if u, ok := fieldDict.(unadornedTermsReader); ok {
		unadorned, err = u.UnadornedTermsReader(nctx, terms)
	}
	dictBytesRead := fieldDict.BytesRead()
	if fd, ok := fieldDict.(index.FieldDict); ok {
		if cerr := fd.Close(); cerr != nil && err == nil {
			err = cerr
		}
	}
	if err != nil || unadorned == nil {
		if unadorned != nil {
			_ = unadorned.Close()
		}
		return nil, err
	}

	if nctx != nil {
		reportIOStats(nctx, dictBytesRead)
		search.RecordSearchCost(nctx, search.AddM, dictBytesRead)
	}
	// as optimizeCompositeSearcher builds it
	s, err := newTermSearcherFromReader(ctx, indexReader, unadorned,
		[]byte("disjunction:unadorned"), "*", 1.0, options)
	if err != nil {
		return nil, err
	}
	return s, nil
}

// termSearchersLimited reports whether a per-search limit on leaf term
// searchers is set (search.MaxTermSearchersKey).
func termSearchersLimited(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	limit, ok := ctx.Value(search.MaxTermSearchersKey).(int)
	return ok && limit > 0
}
