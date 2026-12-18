# kassist — one-page brief

**What it is.** An internal assistant that answers employees' questions from the company's
own documents — policies, handbooks, price lists, spreadsheets — and shows the exact source
for every answer. When the documents don't contain the answer, it says so instead of
guessing.

**Try it yourself:** <https://kassist-demo.streamlit.app> — one click to sign in as **User**
or **HR**, then ask about the fictional demo company's policies, products and offices. The
HR-only questions show access control: refused for User, answered for HR.

![Answer with its source](images/ask.jpg)

## Why it matters

* **Less time searching.** "How many leave days carry over?", "What's the hotel limit in
  Mumbai?", "Which SKU is the Orbit Gateway Edge?" — answered in about a second, with the
  page or row it came from.
* **Trustworthy by design.** Every sentence must cite a source, and the citation is checked
  against the text before the answer is shown. Measured on a 73-question test set: 98.6 %
  correct outcome (answer or refuse), 100 % of citations accurate, and 100 % of answers
  judged faithful to their sources.
* **Safe for confidential documents.** Each document is visible only to the groups chosen
  when it is uploaded (e.g. salary bands → HR only); the assistant behaves as if other
  documents don't exist. Manipulation attempts and personal data are caught before they
  reach the AI model.

## What it does today

| | |
|---|---|
| Documents | PDF, Word, Excel, CSV, HTML, Markdown, text — uploaded by admins, indexed automatically |
| Sign-in | Company account (Microsoft or Google), or API keys for integrations |
| Answers | Grounded with citations; follow-up questions understood; refuses when unsupported |
| Admin | Document management, usage dashboard (questions, people, helpfulness, top documents) |
| Quality | Automatic evaluation on every code change; changes that lower quality are blocked |
| Operations | HTTPS, nightly backups with tested restore, monitoring, audit log of every answer |

![Usage dashboard](images/usage.jpg)

## Cost

**No monthly cost** for the pilot: a free Oracle Cloud server, the free tier of a hosted
AI model (Groq), and a local AI model on the server as automatic fallback. For confidential
collections, **private mode** keeps everything on the server — no question or document
leaves it — at the cost of slower answers (20–60 s).

Scaling up later is a configuration change, not a rebuild: a paid AI model for speed and
volume, and a larger server or managed databases for more users.

## Security in one paragraph

HTTPS only; company sign-in with automatic expiry; document-level access control enforced
inside the search; prompt-injection and sensitive-data guardrails; every answer recorded
with who asked; hardened containers with no exposed databases; secrets generated on the
server and never stored in code; dependencies and images scanned for vulnerabilities on
every change. Details: [SECURITY.md](../SECURITY.md).

## Suggested next steps

1. **Pilot** with one department (e.g. HR policies) for 2–4 weeks; watch the Usage page.
2. **IT review** of data handling: approve the hosted model for normal documents, or use
   private mode.
3. **Decide** after the pilot: wider rollout, more document sources (SharePoint, Google
   Drive), or a paid model for faster answers at volume.
