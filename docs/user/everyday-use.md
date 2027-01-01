# Everyday use

Most of the time you can forget Tender is there. These are the few things you might want to do. Type each one in a terminal.

| To do this | Type |
| --- | --- |
| See if the computer is connected and which models it is running | `tender status` |
| Pause, to free up the computer for something else, such as gaming or a big job. Tender finishes what it's doing, takes no new work and closes its models so the memory is yours again. It stays paused after a restart, until you resume it | `sudo tender pause` |
| Resume, so the computer takes work again. Starting the models can take a few minutes | `sudo tender resume` |
| Check that the computer is set up right, and find out what to fix if it isn't | `sudo tender doctor` |
| See what Tender has been doing, for example to send to your admin | `tender logs` |
| Remove the computer from Roundhouse for good | `sudo tender leave` |

On Windows you can pause and resume from PowerShell, without opening Ubuntu or typing a password:

```powershell
wsl -u root tender pause
wsl -u root tender resume
```

`tender drain` and `tender undrain` still work too; they are the old names.

## If something seems wrong

Run `sudo tender doctor`. It checks the computer and Tender one thing at a time and prints a line for each:

- **ok** means that part is fine.
- **warn** means Tender works, but not as well as it could. For example, the disk has less room than Tender is allowed to use, or Windows may switch Linux off when no window is open.
- **FAIL** means Tender can't work until you fix it.

On a computer with an NVIDIA graphics card, the **CUDA** line says whether its driver is new enough for vLLM. When the driver is a little old, Tender fetches NVIDIA's add-on that lets vLLM run anyway, and the line says so. If it warns, this graphics card doesn't accept that add-on, so models that run on vLLM can't load here until you update the graphics card driver; models in GGUF format still work.

On Linux, the **Temperature** line shows how hot the processor and the NVIDIA graphics card are right now. Roundhouse graphs the same numbers. Macs don't show one, and on Windows (WSL) only the graphics card shows.

On a computer with an NVIDIA graphics card, the **GPU power** line shows how much power the graphics card draws right now, in watts. It counts the graphics card only, not the whole computer. On a DGX Spark it reads low, a few watts when idle, because it covers only the graphics part of the chip. Roundhouse graphs it too. Macs don't show one.

Under each warn or FAIL line is a **Fix:** line that says what to do. Tender never installs graphics card drivers for you, so some fixes are steps you take yourself. When you're done, run `sudo tender doctor` again to check.

`tender join` runs the same checks before it connects. If one fails, it stops and your join code stays unused, so you can fix the problem and paste the same line again.

## If your admin removed the computer

If your admin removed the computer in Roundhouse, it stops getting work, and `sudo tender doctor` says Roundhouse no longer accepts it. To bring it back, ask your admin for a new **Add a machine** line and paste it. Tender sees that the old connection is gone and joins the computer again as a new machine. Models it already downloaded stay on the disk. Your admin can see the downloaded models in Roundhouse and delete ones the computer no longer runs to free space; Tender never deletes a model that is in use. If the computer's clock is wrong, Roundhouse turns it away too; Tender says so instead, and you fix the time and paste the same line again.

The line won't put an older Tender on a computer that's already connected. Tender says so and changes nothing.

Pasting the line on a computer that is still connected only updates Tender. It keeps the computer as it is and doesn't use up the join code.

## Good to know

- **Your conversations stay private.** Tender never saves what people ask the models or what the models answer.
- **Updates are handled for you.** Your admin updates Tender from Roundhouse, and if an update goes wrong it undoes itself.
- **If a model crashes**, Tender starts it again by itself. If it keeps crashing, Tender stops trying and tells your admin. That includes a model too big for the memory it was given: the computer stops that model, and Tender itself keeps running.
- **Restarts are fine.** After a restart or a power cut, Tender starts again and brings back the same models.
- **If Roundhouse goes down**, the computer keeps running the models it already has.
- **Two computers can share one big model.** Your admin can pair two computers that are joined by a direct cable, such as two DGX Sparks, so each holds half of a model too big for either one. `tender status` then shows a **Pool** line for that model. If one of the two computers is off or the cable is out, the shared model stops until both are back, and it starts again by itself. Other models on each computer keep working.
- **Your admin can copy a model here ahead of time.** Tender then downloads it in the background without starting it, so it starts quickly once your admin puts it to work. It stays inside the disk space Tender is allowed to use, and Roundhouse shows the progress.
- **Computers with an NVIDIA graphics card can also turn speech into text.** Your admin can put a speech model on one, such as for a dictation button in a chat app. It runs next to the other models and takes a few GB of memory. Like conversations, the recordings and the text they become are never saved.
- **Any computer can also find faces in photos.** Your admin can put a face model on a computer, such as for a family photo app that groups photos by who is in them. It uses the processor, not the graphics card, and takes about 1.5 GB of memory. Tender never saves the photos or what it finds in them.
- **Speed notes for vLLM models.** Under a vLLM model, `tender status` can add a line such as "FP4 runs through Marlin (weights only, slower), FlashInfer off". Both mean the model runs slower than this graphics card could. If your admin turned on speculation (the model guesses a few words ahead to answer faster), the line also says how many of those guesses it keeps. When a model can't start with speculation but starts fine without it, Tender runs it without and Roundhouse shows why. Tender tries speculation again the next time your admin changes this computer's models.
