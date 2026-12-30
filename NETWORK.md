# Connecting to AI Learning Lab

For a first run, open [the lab on this computer](http://127.0.0.1:8765/).
That link always refers to the device running the browser. On a phone, it
would point to the phone itself.

## Which addresses are active?

At startup, [main.py](main.py) tries to listen on two addresses. Check the
terminal for an `Open` line for each listener that started successfully.

| Address | Who can connect |
| --- | --- |
| `127.0.0.1:8765` | Programs on the computer running the lab |
| `192.168.1.81:8765` | Devices that can reach that computer on the network, if the second listener starts and the firewall allows access |

The second address is in a [private address range](https://www.rfc-editor.org/rfc/rfc1918#section-3).
Even if your router uses the 192.168.1.x range, it might assign your computer
a different number. The lab does not assign addresses or discover your network.

**The lab has no login.** Anyone who can reach it can view documents and
reports, start training, and delete saved runs. Opening the local link
does not turn off the network listener. Use a trusted network, keep private
material out of shared sessions, and avoid forwarding port 8765 from the internet.

## Try a second device

1. On the Ubuntu computer running the lab, run `ip -4 addr show`. Look for
   the address on the connected Wi-Fi or Ethernet interface.
2. If it is `192.168.1.81` and the terminal prints `Open http://192.168.1.81:8765`,
   open that URL on another device on the same trusted network.
3. If you see `LAN access unavailable`, read the error alongside it. The
   address may be unassigned or the port may already be in use. You can
   continue locally if the terminal printed the local URL.
4. If the listener started but another device cannot connect, check for
   guest Wi-Fi isolation or firewall restrictions. Stop the server with
   Ctrl+C when you finish.

## Change access on your own copy

Stop the server before editing [main.py](main.py) and restart it afterward.

- **Local access only** — change the listener loop to
  `for host in ('127.0.0.1',):`. Verify that only the local URL appears.
- **Another private address** — set `LAN_IP` to the computer's current
  private IPv4 address. The allowed browser origins also use this constant.
  Recheck the address if the router assigns a new one.

Use the exact URL printed by the server. Browser origin checks on requests
do not authenticate users.
