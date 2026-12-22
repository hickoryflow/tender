package node

import (
	"net"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/contract"
)

// linkName is the contract's pattern for interface and RDMA device names.
// A name outside it is left out, since Roundhouse would refuse the heartbeat.
var linkName = regexp.MustCompile(`^[A-Za-z0-9_.-]+$`)

// ReadLinks lists the network interfaces backed by an RDMA device, such as a
// DGX Spark's ConnectX-7 port, from sysfs: each device in
// <sysfs>/class/infiniband names its interfaces under device/net. On a machine
// without RDMA, or off Linux, it returns nil.
func ReadLinks(sysfs string) []contract.Link {
	devs, _ := os.ReadDir(filepath.Join(sysfs, "class", "infiniband"))
	byIface := map[string][]string{}
	for _, d := range devs {
		ifaces, _ := os.ReadDir(filepath.Join(sysfs, "class", "infiniband", d.Name(), "device", "net"))
		for _, i := range ifaces {
			if linkName.MatchString(d.Name()) && linkName.MatchString(i.Name()) && len(i.Name()) <= 15 {
				byIface[i.Name()] = append(byIface[i.Name()], d.Name())
			}
		}
	}
	var links []contract.Link
	for name, rdma := range byIface {
		slices.Sort(rdma)
		l := contract.Link{Interface: name, RDMADevices: rdma}
		dir := filepath.Join(sysfs, "class", "net", name)
		if b, err := os.ReadFile(filepath.Join(dir, "operstate")); err == nil {
			l.Up = strings.TrimSpace(string(b)) == "up"
		}
		// speed reads -1 or fails while the link is down.
		if b, err := os.ReadFile(filepath.Join(dir, "speed")); err == nil {
			if s, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64); err == nil && s > 0 {
				l.SpeedMbps = s
			}
		}
		l.Address = ipv4CIDR(name)
		links = append(links, l)
	}
	slices.SortFunc(links, func(a, b contract.Link) int { return strings.Compare(a.Interface, b.Interface) })
	return links
}

// ipv4CIDR is the interface's first IPv4 address with its prefix length, or "".
func ipv4CIDR(name string) string {
	ifc, err := net.InterfaceByName(name)
	if err != nil {
		return ""
	}
	addrs, _ := ifc.Addrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok && n.IP.To4() != nil {
			ones, _ := n.Mask.Size()
			return n.IP.To4().String() + "/" + strconv.Itoa(ones)
		}
	}
	return ""
}
