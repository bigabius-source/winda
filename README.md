# Winda

**Winda is a Windows LAN chat interface for Google AI Mode.** Run it on a Windows
computer, open its address from a phone or another device on the same Wi-Fi, and
use Google AI Mode through the computer's already-authenticated Chrome profile.

- No Ollama, Gemma, local inference, or model downloads.
- No second browser profile; Winda attaches to the existing Chrome session.
- A mobile-friendly chat page is served on the local network.
- Access is protected by a PIN printed in the Winda console.
- The Windows launcher checks GitHub Releases and installs verified updates.

[Windows installation and setup](GETTING_STARTED.md) · [GitHub Releases](https://github.com/bigabius-source/winda/releases)

## Quick start

1. Install Winda using `Winda-Setup.exe`.
2. In Chrome 144 or newer, open `chrome://inspect/#remote-debugging` and enable
   Remote debugging.
3. Start Winda. When Chrome asks whether to allow the connection, approve it.
4. Copy the LAN URL and PIN from the Winda console to your phone.
5. Open the URL on a device connected to the same local network and enter the PIN.

Winda uses Playwright's `remote-debugging://chrome` connection to attach to the
existing Chrome profile. It does not bypass Chrome's consent prompt. While
connected, Chrome indicates that it is being controlled by automation.

## Security

The web server listens on the LAN interfaces so other devices can connect.
Keep it on a trusted private network, protect access with the PIN, and do not
forward its port to the public internet. The browser debugging connection stays
on the Windows computer's loopback interface.

## Legacy source

The repository still contains the earlier experimental LoCAL2 agent runtime
and its source tests. It is not started or bundled by the Windows Winda app.
Its dependencies are available through the optional `legacy` Python extra.
