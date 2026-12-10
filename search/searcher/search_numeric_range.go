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
	"bytes"
	"context"
	"math"
	"sort"

	"github.com/blevesearch/bleve/v2/numeric"
	"github.com/blevesearch/bleve/v2/search"
	index "github.com/blevesearch/bleve_index_api"
)

func NewNumericRangeSearcher(ctx context.Context, indexReader index.IndexReader,
	min *float64, max *float64, inclusiveMin, inclusiveMax *bool, field string,
	boost float64, options search.SearcherOptions) (search.Searcher, error) {
	// account for unbounded edges
	if min == nil {
		negInf := math.Inf(-1)
		min = &negInf
	}
	if max == nil {
		Inf := math.Inf(1)
		max = &Inf
	}
	if inclusiveMin == nil {
		defaultInclusiveMin := true
		inclusiveMin = &defaultInclusiveMin
	}
	if inclusiveMax == nil {
		defaultInclusiveMax := false
		inclusiveMax = &defaultInclusiveMax
	}
	// find all the ranges
	minInt64 := numeric.Float64ToInt64(*min)
	if !*inclusiveMin && minInt64 != math.MaxInt64 {
		minInt64++
	}
	maxInt64 := numeric.Float64ToInt64(*max)
	if !*inclusiveMax && maxInt64 != math.MinInt64 {
		maxInt64--
	}

	var fieldDict index.FieldDictContains
	var dictBytesRead uint64
	var isIndexed filterFunc
	var err error
	if irr, ok := indexReader.(index.IndexReaderContains); ok {
		fieldDict, err = irr.FieldDictContains(field)
		if err != nil {
			return nil, err
		}

		isIndexed = func(term []byte) bool {
			found, err := fieldDict.Contains(term)
			return err == nil && found
		}

		dictBytesRead = fieldDict.BytesRead()
	}

	// FIXME hard-coded precision, should match field declaration
	termRanges := splitInt64Range(minInt64, maxInt64, 4)
	var terms [][]byte
	if lister, ok := fieldDict.(termsInRangesLister); ok &&
		termRanges.candidatesExceed(numericRangeListMinCandidates) {
		terms, err = termRanges.listIndexed(lister, isIndexed)
		if err != nil {
			if fd, ok := fieldDict.(index.FieldDict); ok {
				_ = fd.Close()
			}
			return nil, err
		}
	} else {
		terms = termRanges.Enumerate(isIndexed)
	}

	// A scoreless range over several terms becomes one "unadorned"
	// disjunction (see newDisjunctionSearcher). When the dictionary can, let
	// it build that union per segment directly, instead of a term searcher
	// per term that is then optimized away. (Too many terms is an error
	// below, as before. With a per-search term searcher limit set, the term
	// searchers are built and counted as before, so the limit is reached
	// exactly where it was.)
	var unadorned index.TermFieldReader
	if !tooManyClauses(len(terms)) && !termSearchersLimited(ctx) &&
		unadornedDisjunctionApplies(ctx, len(terms), 0, options) {
		if u, ok := fieldDict.(unadornedTermsReader); ok {
			unadorned, err = u.UnadornedTermsReader(ctx, terms)
			if err != nil {
				if fd, ok := fieldDict.(index.FieldDict); ok {
					_ = fd.Close()
				}
				return nil, err
			}
		}
	}

	var scored search.ScoredTermSetReader
	if unadorned == nil && len(terms) > 1 && !tooManyClauses(len(terms)) &&
		!termSearchersLimited(ctx) && !disjunctionOverKNN(ctx) &&
		!fieldHasSynonyms(ctx, field) && options.Score != "none" {
		if sr, ok := fieldDict.(search.ScoredTermsReader); ok {
			scored, err = sr.ScoredTermsReader(ctx, terms, options.IncludeTermVectors)
			if err != nil {
				if fd, ok := fieldDict.(index.FieldDict); ok {
					_ = fd.Close()
				}
				return nil, err
			}
		}
	}

	if fieldDict != nil {
		if fd, ok := fieldDict.(index.FieldDict); ok {
			if err = fd.Close(); err != nil {
				if unadorned != nil {
					_ = unadorned.Close()
				}
				if scored != nil {
					_ = scored.Close()
				}
				return nil, err
			}
		}
	}

	if len(terms) < 1 {
		// reporting back the IO stats with respect to the dictionary
		// loaded, using the context
		if ctx != nil {
			reportIOStats(ctx, dictBytesRead)
			search.RecordSearchCost(ctx, search.AddM, dictBytesRead)
		}

		// cannot return MatchNoneSearcher because of interaction with
		// commit f391b991c20f02681bacd197afc6d8aed444e132
		return NewMultiTermSearcherBytes(ctx, indexReader, terms, field,
			boost, options, true)
	}

	// for upside_down
	if isIndexed == nil {
		terms, err = filterCandidateTerms(indexReader, terms, field)
		if err != nil {
			return nil, err
		}
	}

	if tooManyClauses(len(terms)) {
		return nil, tooManyClausesErr(field, len(terms))
	}

	if ctx != nil {
		reportIOStats(ctx, dictBytesRead)
		search.RecordSearchCost(ctx, search.AddM, dictBytesRead)
	}

	if unadorned != nil {
		// as optimizeCompositeSearcher builds it
		s, err := newTermSearcherFromReader(ctx, indexReader, unadorned,
			[]byte("disjunction:unadorned"), "*", 1.0, options)
		if err != nil {
			_ = unadorned.Close()
			return nil, err
		}
		return s, nil
	}

	if scored != nil {
		s, err := newScoredRangeSearcher(ctx, indexReader, scored, terms, field,
			boost, options)
		if err != nil {
			_ = scored.Close()
			return nil, err
		}
		return s, nil
	}

	return NewMultiTermSearcherBytes(ctx, indexReader, terms, field,
		boost, options, true)
}

func fieldHasSynonyms(ctx context.Context, field string) bool {
	if ctx == nil {
		return false
	}
	if fts, ok := ctx.Value(search.FieldTermSynonymMapKey).(search.FieldTermSynonymMap); ok {
		if ts, exists := fts[field]; exists && len(ts) > 0 {
			return true
		}
	}
	return false
}

// unadornedTermsReader is implemented by field dictionaries that can build,
// for a set of terms, the term field reader that the "disjunction:unadorned"
// optimization would produce from one term searcher per term (scorch's
// IndexSnapshotFieldDict). It returns nil, nil when it can't, and the caller
// builds the term searchers.
type unadornedTermsReader interface {
	UnadornedTermsReader(ctx context.Context, terms [][]byte) (index.TermFieldReader, error)
}

func filterCandidateTerms(indexReader index.IndexReader,
	terms [][]byte, field string) (rv [][]byte, err error) {

	fieldDict, err := indexReader.FieldDictRange(field, terms[0], terms[len(terms)-1])
	if err != nil {
		return nil, err
	}

	// enumerate the terms and check against list of terms
	tfd, err := fieldDict.Next()
	for err == nil && tfd != nil {
		termBytes := []byte(tfd.Term)
		i := sort.Search(len(terms), func(i int) bool { return bytes.Compare(terms[i], termBytes) >= 0 })
		if i < len(terms) && bytes.Equal(terms[i], termBytes) {
			rv = append(rv, terms[i])
		}
		terms = terms[i:]
		tfd, err = fieldDict.Next()
	}

	if cerr := fieldDict.Close(); cerr != nil && err == nil {
		err = cerr
	}

	return rv, err
}

type termRange struct {
	startTerm []byte
	endTerm   []byte
}

// Enumerate returns every byte string of len(startTerm) bytes from startTerm
// to endTerm inclusive (counting in base 256) that passes filter (all of
// them if filter is nil). It increments one buffer in place and copies only
// the strings it returns.
func (t *termRange) Enumerate(filter filterFunc) [][]byte {
	var rv [][]byte
	next := append([]byte(nil), t.startTerm...)
	for bytes.Compare(next, t.endTerm) <= 0 {
		if filter == nil || filter(next) {
			rv = append(rv, append([]byte(nil), next...))
		}
		if !incrementBytesInPlace(next) {
			break // wrapped around past 0xff...ff
		}
	}
	return rv
}

// incrementBytes returns a copy of in plus one, in big-endian base 256.
func incrementBytes(in []byte) []byte {
	rv := append([]byte(nil), in...)
	incrementBytesInPlace(rv)
	return rv
}

// incrementBytesInPlace adds one to in, a big-endian base-256 number. It
// returns false if in was all 0xff bytes (and is now all zeros).
func incrementBytesInPlace(in []byte) bool {
	for i := len(in) - 1; i >= 0; i-- {
		in[i]++
		if in[i] != 0 {
			// didn't overflow, so stop
			return true
		}
	}
	return false
}

type termRanges []*termRange

func (tr termRanges) Enumerate(filter filterFunc) [][]byte {
	var rv [][]byte
	for _, tri := range tr {
		trie := tri.Enumerate(filter)
		rv = append(rv, trie...)
	}
	return rv
}

// numCandidates returns the number of strings Enumerate visits, or
// math.MaxUint64 if that doesn't fit in a uint64.
func (t *termRange) numCandidates() uint64 {
	s, e := t.startTerm, t.endTerm
	if len(s) != len(e) {
		return math.MaxUint64
	}
	i := 0
	for i < len(s) && s[i] == e[i] {
		i++
	}
	if i == len(s) {
		return 1
	}
	if len(s)-i > 8 || s[i] > e[i] {
		return math.MaxUint64
	}
	var sv, ev uint64
	for j := i; j < len(s); j++ {
		sv = sv<<8 | uint64(s[j])
		ev = ev<<8 | uint64(e[j])
	}
	if ev-sv == math.MaxUint64 {
		return math.MaxUint64
	}
	return ev - sv + 1
}

// candidatesExceed reports whether tr.Enumerate would visit more than limit
// candidates.
func (tr termRanges) candidatesExceed(limit uint64) bool {
	var n uint64
	for _, r := range tr {
		c := r.numCandidates()
		if c > limit-n {
			return true
		}
		n += c
	}
	return false
}

// numericRangeListMinCandidates: a numeric range whose sub-ranges hold more
// candidate values than this is resolved by listing the terms each segment
// actually holds (termsInRangesLister); a smaller one by probing each
// candidate with Contains, which is cheaper when there are only a few. An
// open-ended bound such as "> 0" has about 260 candidates and a date cutoff
// about 130; equality and short ranges have 1-30.
const numericRangeListMinCandidates = 100

// termsInRangesLister is implemented by field dictionaries that can list the
// terms they hold within byte ranges without a lookup per candidate value
// (scorch's IndexSnapshotFieldDict, as returned by FieldDictContains).
type termsInRangesLister interface {
	// TermsInRanges returns, in ascending byte order and without duplicates,
	// the terms t with starts[k] <= t <= ends[k] for some k. The ranges must
	// be sorted and must not overlap.
	TermsInRanges(starts, ends [][]byte) ([][]byte, error)
}

// listIndexed returns the same terms, in the same order, as
// tr.Enumerate(filter) when filter tests membership in the dictionary behind
// lister: the indexed terms that have the same length as a sub-range's
// endpoints and lie between them.
func (tr termRanges) listIndexed(lister termsInRangesLister,
	filter filterFunc) ([][]byte, error) {
	starts := make([][]byte, 0, len(tr))
	ends := make([][]byte, 0, len(tr))
	for _, r := range tr {
		// splitInt64Range emits sub-ranges in ascending byte order (by
		// shift, then lower before upper); the lister needs that.
		if len(ends) > 0 && bytes.Compare(ends[len(ends)-1], r.startTerm) >= 0 {
			return tr.Enumerate(filter), nil
		}
		starts = append(starts, r.startTerm)
		ends = append(ends, r.endTerm)
	}
	found, err := lister.TermsInRanges(starts, ends)
	if err != nil {
		return nil, err
	}
	var rv [][]byte
	for _, r := range tr {
		j := sort.Search(len(found), func(j int) bool {
			return bytes.Compare(found[j], r.startTerm) >= 0
		})
		for ; j < len(found) && bytes.Compare(found[j], r.endTerm) <= 0; j++ {
			// Enumerate only produces strings of the endpoints' length.
			if len(found[j]) == len(r.startTerm) {
				rv = append(rv, found[j])
			}
		}
	}
	return rv, nil
}

func splitInt64Range(minBound, maxBound int64, precisionStep uint) termRanges {
	rv := make(termRanges, 0)
	if minBound > maxBound {
		return rv
	}

	for shift := uint(0); ; shift += precisionStep {

		diff := int64(1) << (shift + precisionStep)
		mask := ((int64(1) << precisionStep) - int64(1)) << shift
		hasLower := (minBound & mask) != int64(0)
		hasUpper := (maxBound & mask) != mask

		var nextMinBound int64
		if hasLower {
			nextMinBound = (minBound + diff) &^ mask
		} else {
			nextMinBound = minBound &^ mask
		}
		var nextMaxBound int64
		if hasUpper {
			nextMaxBound = (maxBound - diff) &^ mask
		} else {
			nextMaxBound = maxBound &^ mask
		}

		lowerWrapped := nextMinBound < minBound
		upperWrapped := nextMaxBound > maxBound

		if shift+precisionStep >= 64 || nextMinBound > nextMaxBound ||
			lowerWrapped || upperWrapped {
			// We are in the lowest precision or the next precision is not available.
			rv = append(rv, newRange(minBound, maxBound, shift))
			// exit the split recursion loop
			break
		}

		if hasLower {
			rv = append(rv, newRange(minBound, minBound|mask, shift))
		}
		if hasUpper {
			rv = append(rv, newRange(maxBound&^mask, maxBound, shift))
		}

		// recurse to next precision
		minBound = nextMinBound
		maxBound = nextMaxBound
	}

	return rv
}

func newRange(minBound, maxBound int64, shift uint) *termRange {
	maxBound |= (int64(1) << shift) - int64(1)
	minBytes := numeric.MustNewPrefixCodedInt64(minBound, shift)
	maxBytes := numeric.MustNewPrefixCodedInt64(maxBound, shift)
	return newRangeBytes(minBytes, maxBytes)
}

func newRangeBytes(minBytes, maxBytes []byte) *termRange {
	return &termRange{
		startTerm: minBytes,
		endTerm:   maxBytes,
	}
}
