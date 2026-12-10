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

import index "github.com/blevesearch/bleve_index_api"

// TwoPhaseSearcher is an optional interface implemented by searchers that can
// advance across candidate document IDs without decoding posting payloads,
// term vectors, positional matches, or scores until ConfirmCurrent is called.
//
// Contract:
//   - NextDocID and AdvanceDocID position the searcher at the next candidate
//     document ID (>= id for AdvanceDocID) and return (docID, true, nil),
//     reusing dst when supplied. Returning (nil, false, nil) signals exhaustion.
//   - Calling NextDocID or AdvanceDocID again without calling ConfirmCurrent
//     skips the previous candidate without decoding its payload.
//   - ConfirmCurrent materializes and scores the current candidate. If a
//     secondary verification phase (such as positional/interval matching)
//     rejects the candidate, ConfirmCurrent returns (nil, nil).
type TwoPhaseSearcher interface {
	NextDocID(ctx *SearchContext, dst index.IndexInternalID) (index.IndexInternalID, bool, error)
	AdvanceDocID(ctx *SearchContext, id index.IndexInternalID, dst index.IndexInternalID) (index.IndexInternalID, bool, error)
	ConfirmCurrent(ctx *SearchContext) (*DocumentMatch, error)
}
