Learning what each animal looks like ran all pictures through the network 4096 at a time, 1.6 GB more of the graphics card with the deep network; with another program on the card a social video stood still for 10 minutes and the batch stopped it. Now 1024 at a time (0.4 GB, no slower), and a card with under 1.5 GB free is left for the processor.

Session 30 (2026-12-03). In the second run of the owner's social videos, video 2 failed: "made no progress for 10
minutes while learning what each animal looks like". The project database showed it alone on the card, progress
frozen at training step ~20 of 4000 (the first check, which embeds every picture) while the worker stayed alive. The
drawn social suite was training on the same card at the time. On Windows a CUDA allocation beyond the card's memory
spills into the computer's memory and crawls (the same as the 29 h training of session 24). The same video alone on
the processor never went silent for more than 20 s (`eval/out/si/gaps_v2_cpu2.log`: learning 712 s, whole video 19 min).

**Measured** (RTX 4060 laptop, deep network, 18,000 pictures of 40 px): 4096 at a time 1.6 GB extra, 0.74 s; 1024
at a time 0.4 GB, 0.54 s. `vole.identity.learn.EMBED_CHUNK`, `gpu_has_room` (`torch.cuda.mem_get_info`), recorded as
`gpu_full` in the learned-identity record. The third run (three videos at once, card free) finished all three.

**Words.** When the batch's card lock is held by another video, learning uses the processor; the record said
"processor (no GPU found)". It now says "processor (the graphics card was busy)", "processor (VOLE_DEVICE=cpu)", or
"processor" in the installed program, whose PyTorch has no graphics-card support.
