// Command tender is the Roundhouse node client.
package main

import (
	"fmt"
	"os"
)

const usage = `usage: tender <command>

commands:
  join <roundhouse-url> <token>  enroll this node and start the service
  status                         show connection, placement and models
  logs                           follow the service log
  drain                          stop taking new requests
  leave                          unload models and deregister this node
  run                            run the service in the foreground (used by systemd and launchd)
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	fmt.Fprintf(os.Stderr, "tender: %s is not implemented yet\n", os.Args[1])
	os.Exit(1)
}
