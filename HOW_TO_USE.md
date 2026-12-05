# How to use
1. Back up or commit your project (git add -A && git commit -m "before audit").
2. Copy AGENTS.md and the .opencode folder into the project root. If you already have an AGENTS.md, merge instead of overwriting.
3. Restart OpenCode in the project folder.
4. Run in order, using /new between big steps:
   /audit
   /fix
   /lifecycle data      (then eda, preprocess, baseline, train, federated, evaluate, explain, deploy, monitor)
   /docs
5. Review changes (git diff) and commit after each step.

If .opencode is hidden in your file manager, turn on "show hidden files".
