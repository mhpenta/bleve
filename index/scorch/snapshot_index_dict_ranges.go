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

package scorch

import (
	"bytes"
	"fmt"
	"sort"

	segment "github.com/blevesearch/scorch_segment_api/v2"
)

// TermsInRanges returns the distinct terms t of the field, across all
// segments, with starts[k] <= t <= ends[k] (byte order, inclusive) for some
// k. The ranges must be sorted and must not overlap. Terms are returned in
// ascending byte order. Unlike probing each value of a range with Contains,
// it skips the gaps where no terms exist.
//
// It is only valid on a dictionary returned by FieldDictContains.
func (i *IndexSnapshotFieldDict) TermsInRanges(starts, ends [][]byte) ([][]byte, error) {
	if len(starts) != len(ends) {
		return nil, fmt.Errorf("TermsInRanges: %d starts, %d ends", len(starts), len(ends))
	}
	// Drop empty ranges: the automaton assumes every endpoint is in a range.
	var s2, e2 [][]byte
	for k := range starts {
		if bytes.Compare(starts[k], ends[k]) > 0 {
			continue
		}
		if len(e2) > 0 && bytes.Compare(e2[len(e2)-1], starts[k]) >= 0 {
			return nil, fmt.Errorf("TermsInRanges: ranges not sorted or overlapping at %d", k)
		}
		s2, e2 = append(s2, starts[k]), append(e2, ends[k])
	}
	starts, ends = s2, e2
	if len(starts) == 0 || len(i.cursors) == 0 {
		return nil, nil
	}
	// The snapshot doesn't change, so neither does the answer: searches that
	// repeat a range (a date cutoff, say) list its terms once.
	var key []byte
	if i.snapshot != nil && len(i.cursors) == len(i.snapshot.segment) {
		key = lookupCacheKey(nil, 'r', i.field, starts, ends)
		if v, ok := i.snapshot.lookups.get(key); ok {
			cached := v.([][]byte)
			return append(make([][]byte, 0, len(cached)), cached...), nil
		}
	}
	var all []string
	collect := func(itr segment.DictionaryIterator) error {
		for {
			de, err := itr.Next()
			if err != nil {
				return err
			}
			if de == nil {
				return nil
			}
			all = append(all, de.Term)
		}
	}
	// One pass per segment: the automaton accepts exactly the union of the
	// ranges, so vellum skips every subtree that holds no matching term.
	a := newRangesAutomaton(starts, ends)
	end := calculateExclusiveEndFromInclusiveEnd(ends[len(ends)-1])
	for _, cursor := range i.cursors {
		itr := automatonIteratorOmitCount(cursor.dict, a, starts[0], end)
		if err := collect(itr); err != nil {
			return nil, err
		}
	}
	if len(i.cursors) > 1 {
		sort.Strings(all)
	}
	rv := make([][]byte, 0, len(all))
	for n, t := range all {
		if n > 0 && t == all[n-1] {
			continue
		}
		rv = append(rv, []byte(t))
	}
	if key != nil {
		size := 24 * len(rv)
		for _, t := range rv {
			size += len(t)
		}
		i.snapshot.lookups.put(key, append(make([][]byte, 0, len(rv)), rv...), size)
	}
	return rv, nil
}

// rangesAutomaton accepts exactly the byte strings that lie in one of a set
// of sorted, non-overlapping, inclusive ranges [starts[k], ends[k]].
//
// Its states are the nodes of a trie of all the range endpoints (the only
// prefixes whose membership still depends on later bytes), plus two
// absorbing states: rangesAlways, for a prefix all of whose extensions lie
// strictly inside one range, and rangesDead, for a prefix none of whose
// extensions can match. The automaton is immutable once built, so it can be
// shared by iterators on several segments.
type rangesAutomaton struct {
	starts, ends [][]byte
	nodes        []rangesNode
	edges        []rangesEdge // children of all nodes, grouped by node
	gaps         []int        // gap states of all nodes, grouped by node
}

type rangesNode struct {
	prefix    []byte // shares the endpoint's memory
	b         byte   // last byte of prefix
	parent    int
	lastChild int // during construction
	// children are edges[first : first+numChildren], sorted by byte.
	// gaps[gapsAt+i] is the state for any byte between children i-1 and i
	// (exclusive; before the first child for i == 0, after the last for
	// i == numChildren). No endpoint continues prefix with such a byte, so
	// whether prefix+b lies strictly inside a range is the same for every b
	// in a gap: endpoints that extend prefix compare by their next byte,
	// which is a child byte, and the others by prefix alone.
	first, numChildren, gapsAt int
	isMatch                    bool
}

type rangesEdge struct {
	b    byte
	node int
}

const (
	rangesDead   = -1
	rangesAlways = -2
)

// newRangesAutomaton builds the automaton for sorted, non-overlapping,
// non-empty ranges, in a few allocations.
func newRangesAutomaton(starts, ends [][]byte) *rangesAutomaton {
	a := &rangesAutomaton{starts: starts, ends: ends}
	size := 1
	for k := range starts {
		size += len(starts[k]) + len(ends[k])
	}
	a.nodes = make([]rangesNode, 1, size)
	a.nodes[0] = rangesNode{prefix: starts[0][:0], parent: -1, lastChild: -1}
	// The endpoints s0 <= e0 < s1 <= e1 < ... are inserted in ascending
	// order, so a key can only share a child with the key inserted just
	// before it, and a node's children are created in ascending byte order.
	insert := func(key []byte) {
		n := 0
		for d := 0; d < len(key); d++ {
			if c := a.nodes[n].lastChild; c >= 0 && a.nodes[c].b == key[d] {
				n = c
				continue
			}
			c := len(a.nodes)
			a.nodes = append(a.nodes, rangesNode{prefix: key[:d+1], b: key[d], parent: n, lastChild: -1})
			a.nodes[n].lastChild = c
			a.nodes[n].numChildren++
			n = c
		}
	}
	for k := range starts {
		insert(starts[k])
		insert(ends[k])
	}
	// Lay out the edges and gaps of each node contiguously.
	numEdges := len(a.nodes) - 1
	a.edges = make([]rangesEdge, numEdges)
	a.gaps = make([]int, numEdges+len(a.nodes))
	off, goff := 0, 0
	for n := range a.nodes {
		node := &a.nodes[n]
		node.first, node.gapsAt = off, goff
		off += node.numChildren
		goff += node.numChildren + 1
		node.numChildren = 0 // refilled below
	}
	for c := 1; c < len(a.nodes); c++ { // creation order: ascending per parent
		p := &a.nodes[a.nodes[c].parent]
		a.edges[p.first+p.numChildren] = rangesEdge{b: a.nodes[c].b, node: c}
		p.numChildren++
	}
	for n := range a.nodes {
		node := &a.nodes[n]
		node.isMatch = a.inRange(node.prefix)
		children := a.edges[node.first : node.first+node.numChildren]
		lo := 0
		for g := 0; g <= len(children); g++ {
			hi := 255
			if g < len(children) {
				hi = int(children[g].b) - 1
			}
			state := rangesDead
			if lo <= hi && a.strictlyInside(node.prefix, byte(lo)) {
				state = rangesAlways
			}
			a.gaps[node.gapsAt+g] = state
			if g < len(children) {
				lo = int(children[g].b) + 1
			}
		}
	}
	return a
}

// inRange reports whether key lies in one of the ranges.
func (a *rangesAutomaton) inRange(key []byte) bool {
	// first range whose end is >= key
	k := sort.Search(len(a.ends), func(k int) bool { return bytes.Compare(a.ends[k], key) >= 0 })
	return k < len(a.ends) && bytes.Compare(a.starts[k], key) <= 0
}

// cmpExtended compares prefix+b with x in byte order, without allocating.
func cmpExtended(prefix []byte, b byte, x []byte) int {
	n := len(prefix)
	if len(x) <= n {
		if c := bytes.Compare(prefix[:len(x)], x); c != 0 {
			return c
		}
		return 1 // x is a prefix of prefix+b and shorter
	}
	if c := bytes.Compare(prefix, x[:n]); c != 0 {
		return c
	}
	switch {
	case b < x[n]:
		return -1
	case b > x[n]:
		return 1
	case len(x) == n+1:
		return 0
	}
	return -1 // prefix+b is a proper prefix of x
}

// strictlyInside reports whether every extension of prefix+b (itself
// included) lies in one range. It's called only when prefix+b is not a
// prefix of any endpoint, so comparing it with an endpoint decides the
// comparison for all of its extensions too.
func (a *rangesAutomaton) strictlyInside(prefix []byte, b byte) bool {
	k := sort.Search(len(a.ends), func(k int) bool { return cmpExtended(prefix, b, a.ends[k]) < 0 })
	return k < len(a.ends) && cmpExtended(prefix, b, a.starts[k]) > 0
}

func (a *rangesAutomaton) Start() int { return 0 }

func (a *rangesAutomaton) IsMatch(s int) bool {
	if s >= 0 {
		return a.nodes[s].isMatch
	}
	return s == rangesAlways
}

func (a *rangesAutomaton) CanMatch(s int) bool {
	// Every trie node is a prefix of an endpoint, and endpoints match.
	return s != rangesDead
}

func (a *rangesAutomaton) WillAlwaysMatch(s int) bool { return s == rangesAlways }

func (a *rangesAutomaton) Accept(s int, b byte) int {
	if s < 0 {
		return s
	}
	n := &a.nodes[s]
	for i, e := range a.edges[n.first : n.first+n.numChildren] {
		if e.b == b {
			return e.node
		}
		if e.b > b {
			return a.gaps[n.gapsAt+i]
		}
	}
	return a.gaps[n.gapsAt+n.numChildren]
}
