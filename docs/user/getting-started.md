# Getting started

Tender lets a computer help run Roundhouse's AI models. Once a computer is set up, Roundhouse decides which models it runs, and Tender takes care of downloading and starting them. You don't need to do anything day to day.

## What you need

- A computer running Linux, a Windows PC with WSL (Linux inside Windows), or a Mac with an Apple chip (M1 or newer).
- If the computer has an NVIDIA graphics card, its driver must already be installed.
- The computer must be on the same network as Roundhouse, or connected to it through Tailscale.

## Set it up

1. **Get a join code.** Ask your Roundhouse admin for a join code for this computer. Each code works once.
2. **Install Tender** on the computer.
3. **Join Roundhouse.** Open a terminal and type the line below, using your Roundhouse address and your join code. You'll be asked for your computer password.

   ```sh
   sudo tender join https://your-roundhouse-address your-join-code
   ```

4. **Check it worked:**

   ```sh
   tender status
   ```

   It should say the computer is connected. Within a few minutes your admin will see it in Roundhouse.

From now on Tender starts by itself whenever the computer turns on.

## On a Windows PC (WSL)

Windows normally shuts Linux down when nobody is using it, which would take the computer offline. Ask whoever set up WSL to turn that off and have it start with Windows. The technical steps are in [the service notes](../architecture/spikes/service.md).
