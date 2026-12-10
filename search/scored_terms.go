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

package search

import (
	"context"

	index "github.com/blevesearch/bleve_index_api"
)

// ScoredTermMatch holds one matched term's index in the query's term slice
// along with its frequency, norm, and optional term vectors for the current
// document.
type ScoredTermMatch struct {
	TermIdx int
	Doc     index.TermFieldDoc
}

// ScoredTermSetReader iterates the union of documents matching any of a set of
// terms in one field, returning the matching term indices and postings data
// for each visited document.
type ScoredTermSetReader interface {
	// TermCounts returns the live document count for each term in the set,
	// in the same order as the terms slice passed to ScoredTermsReader.
	TermCounts() []uint64
	// Disjoint reports whether every document in the snapshot matches at most
	// one term in the set.
	Disjoint() bool
	// Next advances to the next matching document and returns its matched
	// terms, reusing dst's backing storage when possible. Returns nil, nil
	// when exhausted.
	Next(dst []ScoredTermMatch) ([]ScoredTermMatch, error)
	// Advance seeks to the first matching document >= id and returns its
	// matched terms, reusing dst's backing storage when possible. Returns
	// nil, nil if no such document exists.
	Advance(id index.IndexInternalID, dst []ScoredTermMatch) ([]ScoredTermMatch, error)
	Size() int
	Close() error
}

// ScoredTermsReader is implemented by field dictionaries (such as scorch's
// IndexSnapshotFieldDict) that can iterate and score a disjunction of terms in
// one field without opening one TermFieldReader per term upfront. Returning
// nil, nil declines the optimization so the caller builds per-term searchers.
type ScoredTermsReader interface {
	ScoredTermsReader(ctx context.Context, terms [][]byte,
		includeTermVectors bool) (ScoredTermSetReader, error)
}
