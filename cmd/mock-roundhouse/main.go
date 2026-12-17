// Command mock-roundhouse runs the mock Roundhouse control API for local
// testing of Tender. See internal/mockroundhouse for the /admin routes.
package main

import (
	"flag"
	"log"
	"net/http"

	"github.com/hickoryflow/tender/internal/mockroundhouse"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:8480", "address to listen on; /admin has no authentication")
	contractPath := flag.String("contract", "api/openapi.yaml", "OpenAPI file to validate request bodies against; empty to skip")
	tenderDir := flag.String("tender-dir", "", "directory served at /tender/, as Roundhouse serves install.sh and tender-<os>-<arch>[.sha256]")
	flag.Parse()

	var opts mockroundhouse.Options
	if *contractPath != "" {
		c, err := mockroundhouse.LoadContract(*contractPath)
		if err != nil {
			log.Fatalf("loading contract: %v", err)
		}
		opts.Contract = c
	}
	srv, err := mockroundhouse.New(opts)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("mock roundhouse on http://%s (contract %q)", *listen, *contractPath)
	log.Printf("join token: %s", srv.IssueJoinToken())
	var h http.Handler = srv
	if *tenderDir != "" {
		mux := http.NewServeMux()
		mux.Handle("/tender/", http.StripPrefix("/tender/", http.FileServer(http.Dir(*tenderDir))))
		mux.Handle("/", srv)
		h = mux
	}
	log.Fatal(http.ListenAndServe(*listen, h))
}
