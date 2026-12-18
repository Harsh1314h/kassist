# The live demo

**<https://kassist-demo.streamlit.app>**

A free, always-available link where anyone can try kassist on a **fictional company's**
documents — no installation, no account. It runs the real system (the same code as a
production deployment) inside one process on **Streamlit Community Cloud**:

* the API, search index (in memory) and database (SQLite) start inside the app and index
  the 7 demo documents through the normal ingestion pipeline;
* visitors sign in with one click as **User** (an employee) or **HR** — there is no admin
  identity, so nobody can upload or delete documents;
* each visitor may ask 20 questions per hour and the whole demo 300 per day, which keeps
  it inside the free Groq quota.

**Never load real company documents into the demo.** The link is public. Real documents
belong in a proper deployment ([DEPLOYMENT.md](DEPLOYMENT.md)).

Code: [`demo/streamlit_app.py`](../demo/streamlit_app.py) (entry point),
[`ui/demo.py`](../ui/demo.py) (in-process backend, personas, limits),
[`demo/requirements.txt`](../demo/requirements.txt) (pinned from `uv.lock`),
[`demo/eval/`](../demo/eval/) (the published evaluation results the Quality page shows).

## Deploy it (once, about 10 minutes)

1. Go to **<https://share.streamlit.io>** → **Continue with GitHub** → allow Streamlit to
   access your repositories (it needs the private `kassist` repository).
2. **Create app → Deploy a public app from GitHub** (that is the option's name; the app
   starts private because the repository is private — step 5 makes it public):

   | Field | Value |
   |---|---|
   | Repository | `Harsh1314h/kassist` |
   | Branch | `main` |
   | Main file path | `demo/streamlit_app.py` |
   | App URL | choose a name, e.g. `kassist-demo` → `https://kassist-demo.streamlit.app` |

3. **Advanced settings**:
   * **Python version: 3.12**
   * **Secrets** — paste, with your own key from <https://console.groq.com/keys>:

     ```toml
     GROQ_API_KEY = "gsk_..."
     ```

4. **Deploy.** The first build installs the dependencies (about 5–10 minutes), then the
   first visit loads the AI models and indexes the documents (about a minute).
5. **Make it public:** app menu (⋮) → **Settings → Sharing → "This app is public and
   searchable"** → Save. The repository and its code stay private; only the running app
   becomes visible.
6. Open the app in a private browser window (to see it as a manager would), sign in as
   User, click a suggested question.

The app redeploys by itself whenever `main` changes.

**It sleeps.** After a period without visitors Community Cloud puts the app to sleep; the
next visitor sees a *"Yes, get this app back up!"* button and waits about a minute. Open it
yourself a few minutes before a meeting or before sending the link.

**Limits.** Community Cloud gives an app roughly 2.7 GB of memory; the demo measured
about 1 GB. Free-tier limits can change — if the demo ever stops fitting, run it on your
own PC with `uv run --group ui streamlit run demo/streamlit_app.py`.

## Showing it to managers (10 minutes)

1. **The problem** (30 s): people hunt through policies, spreadsheets and PDFs; answers
   from AI chatbots can't be trusted because they make things up.
2. **Sign in as User.** Click *Travel · PDF*. Point out: the answer, the
   **Sources** panel (file, section, page, the exact passage), the "Verified answer" status.
3. **Different formats:** *Products · CSV* (a spreadsheet row), *Offices · Excel*,
   *Onboarding · Word*. Same experience for every file type.
4. **Follow-up:** after the travel answer, type *"and who approves it?"*.
5. **No hallucination:** *Not in the documents* — it refuses rather than inventing a
   dress code.
6. **Access control:** click an *HR only* question as **User** → refused. Switch to **HR**,
   click the same question → the salary band, with its source. Same question, different
   person, different rights. The suggested questions are grouped so this is easy to show.
7. **Safety:** *Manipulation attempt* → blocked.
8. **Quality page:** the measured numbers — retrieval finds the right source first 98 % of
   the time, answers are judged faithful to their sources, attacks are blocked.
9. **What the full version adds** (*About this demo*): company sign-in, document
   management, a usage dashboard, audit log, private mode, and running on the company's
   own server for free.
