# Everyday use

Most of the time you can forget Tender is there. These are the few things you might want to do. Type each one in a terminal.

| To do this | Type |
| --- | --- |
| See if the computer is connected and which models it is running | `tender status` |
| Free up the computer for something else, such as gaming or a big job. Tender finishes what it's doing, takes no new work and closes its models so the memory is yours again | `sudo tender drain` |
| Let the computer take work again. Starting the models can take a few minutes | `sudo tender undrain` |
| See what Tender has been doing, for example to send to your admin | `tender logs` |
| Remove the computer from Roundhouse for good | `sudo tender leave` |

## Good to know

- **Your conversations stay private.** Tender never saves what people ask the models or what the models answer.
- **Updates are handled for you.** Your admin updates Tender from Roundhouse, and if an update goes wrong it undoes itself.
- **If a model crashes**, Tender starts it again by itself. If it keeps crashing, Tender stops trying and tells your admin.
- **Restarts are fine.** After a restart or a power cut, Tender starts again and brings back the same models.
- **If Roundhouse goes down**, the computer keeps running the models it already has.
