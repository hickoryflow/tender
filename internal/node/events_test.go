package node

import (
	"fmt"
	"testing"

	"github.com/hickoryflow/tender/internal/contract"
)

// A model's newer download progress replaces its progress still waiting, so a
// backlog never holds up ready; progress already being posted is left alone.
func TestReportCoalescesProgress(t *testing.T) {
	n := &Node{kick: make(chan struct{}, 1)}
	prog := func(model string, done int64) contract.Event {
		return contract.Event{Type: contract.EventDownloadProgress, Model: model, BytesDone: done}
	}
	n.report(prog("a", 10))
	n.report(prog("b", 10))
	n.report(prog("a", 20))
	n.sending = 2 // b and a@20 are being posted
	n.report(prog("a", 30))
	n.report(prog("a", 40))
	n.report(contract.Event{Type: contract.EventReady, Model: "a"})
	var got []string
	for _, e := range n.events {
		got = append(got, fmt.Sprintf("%s:%s:%d", e.Model, e.Type, e.BytesDone))
	}
	want := []string{"b:download_progress:10", "a:download_progress:20", "a:download_progress:40", "a:ready:0"}
	if len(got) != len(want) {
		t.Fatalf("queue = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("queue = %v, want %v", got, want)
		}
	}

	// Full: the waiting progress goes first, never an event being posted.
	for len(n.events) < maxQueuedEvents {
		n.report(contract.Event{Type: contract.EventLoaded, Model: "x"})
	}
	n.report(contract.Event{Type: contract.EventFailed, Model: "c"})
	if len(n.events) != maxQueuedEvents || n.events[0].Model != "b" || n.events[2].BytesDone == 40 {
		t.Fatalf("full queue dropped the wrong event: len %d, head %+v %+v %+v", len(n.events), n.events[0], n.events[1], n.events[2])
	}
}
