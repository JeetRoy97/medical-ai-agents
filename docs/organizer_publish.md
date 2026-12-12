# Organizer publication

Target: `JeetRoy97/medical-ai-agents`, public, branch `main`.

Use the connected GitHub plugin with write access, or an authenticated GitHub CLI on your own machine. Do not share a GitHub token in chat.

For a local copy of this prepared repository, the GitHub CLI can create and upload it:

```bash
cd medical-ai-agents-workshop
gh auth login
gh api user --jq .login
# Confirm that the preceding command says jeetroy97.
gh repo create JeetRoy97/medical-ai-agents --public --source=. --remote=origin --push
```

If the empty remote repository already exists instead:

```bash
git remote add origin https://github.com/JeetRoy97/medical-ai-agents.git
git push -u origin main
```

Before circulating: run the Colab badge on an actual T4, confirm all checks and inference calls, then retain the readiness JSON. Test Kaggle separately before describing it as validated. No actual cloud GPU run has been performed during preparation of this package.

Text data is directly browsable. Binary assets are restored from checksummed ZIP parts in data_archive/; each part is below GitHub's per-file limit. Keep attribution and evaluation references intact. Check notebook outputs are cleared before each publish. Never publish weights, environment files or credentials.
