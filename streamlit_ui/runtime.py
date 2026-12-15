"""Run the original notebook callbacks behind Streamlit's reruns."""

import json
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/01_hospital_intake_medgemma.ipynb"
SESSION_GLOBALS = ("screen", "current_patient", "intake_state", "_intake_history_job")
KOLKATA = ZoneInfo("Asia/Kolkata")
REGISTRATION = "Patient Registration"
MEDICAL_RECORDS = "Medical Records"
DOCUMENTATION = "Visit Documentation"


class IntakeSession:
    def __init__(self):
        self.globals = {}
        self.future = None
        self.activity = deque(maxlen=80)
        self.patient_log = deque(maxlen=30)
        self.log_lock = Lock()
        self.error = None
        self.operation = ""
        self.case_number = 0

    @property
    def busy(self):
        return self.future is not None and not self.future.done()

    def log(self, message, agent, *, patient=False):
        event = (datetime.now(KOLKATA).strftime("%H:%M:%S"), agent, message)
        with self.log_lock:
            self.activity.appendleft(event)
            if patient:
                self.patient_log.appendleft(event)

    def events(self, patient=False):
        with self.log_lock:
            return list(self.patient_log if patient else self.activity)

    def next_case(self):
        self.case_number += 1
        with self.log_lock:
            self.patient_log.clear()
            self.activity.clear()


class NotebookLog(logging.Handler):
    def __init__(self, session, agent):
        super().__init__()
        self.session = session
        self.agent = agent

    def emit(self, record):
        message = record.getMessage()
        agent = self.agent
        if message.startswith("History"):
            agent = MEDICAL_RECORDS
        elif message.startswith(("Summary", "New patient summary", "Existing patient summary")):
            agent = DOCUMENTATION
        elif message.startswith(("Department", "Patient ID")):
            agent = REGISTRATION
        self.session.log(message, agent)


class NotebookRuntime:
    def __init__(self):
        self.namespace = {"__name__": "__streamlit_intake__"}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="intake")
        self.initialized = False

    def warm_up(self):
        self.initialize()
        self.namespace["initialize_model"]()

    def initialize(self):
        if self.initialized:
            return
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        # Notebook 03 installs the pinned release before the server starts.
        workflow = {
            "reception-initialization", "verify-release", "hospital-settings",
            "reception-initialization-2", "reception-initialization-3", "shared-state",
            "intake-form-settings", "reception-role-and-questions", "case-selector",
            "load-helpers", "reception-initialization-5", "reception-tools",
            "history-agent-and-settings", "history-helper-functions-6-part-2",
            "history-tools", "intake-graph-setup", "intake-graph-setup-3", "qa-display",
        }
        setup = "".join(cells[3]["source"]).split("subprocess.check_call([sys.executable")[0]
        exec(compile(setup, "workshop setup", "exec"), self.namespace)
        for cell in cells:
            if cell.get("id") not in workflow:
                continue
            source = "".join(cell["source"])
            if cell["id"] == "verify-release":
                # Only the Colab kernel can request secrets from the browser.
                source = source.replace("ready.configure_cache()",
                    'ready.configure_cache()\nready.get_private_token = lambda: os.environ["HF_TOKEN"]')
            exec(compile(source, cell["id"], "exec"), self.namespace)
            if cell["id"] == "verify-release" and not self.namespace["access_verified"]:
                raise RuntimeError("Check GPU availability, HF_TOKEN and MedGemma access in Colab.")
        self.namespace.pop("screen").close()
        self.namespace.pop("current_patient", None)
        self.initialized = True

    def submit(self, session, operation, agent, callback=None):
        if session.busy:
            return
        session.operation = operation
        session.error = None
        if callback is None or operation == "New intake / Reset":
            session.next_case()
        session.log(f"{operation} started", agent, patient=True)
        session.future = self.executor.submit(self.run, session, operation, agent, callback)

    def run(self, session, operation, agent, callback):
        namespace = self.namespace
        logger = logging.getLogger("intake_workshop")
        handler = NotebookLog(session, agent)
        try:
            self.initialize()
            logger.addHandler(handler)
            namespace.update(session.globals)
            if "screen" not in session.globals:
                namespace["screen"] = namespace["widgets"].VBox()
            session.globals["screen"] = namespace["screen"]
            job_before = namespace.get("_intake_history_job")
            if callback is None:
                namespace["start_intake"]()
            else:
                callback()
            job = namespace.get("_intake_history_job")
            if job and job is not job_before:
                job["thread"].join()
            self.record_outcome(session, operation, agent, namespace)
        except Exception as error:
            session.error = str(error)
            session.log(f"{operation} failed ({type(error).__name__})", agent, patient=True)
        finally:
            logger.removeHandler(handler)
            for name in SESSION_GLOBALS:
                if name in namespace:
                    session.globals[name] = namespace.pop(name)

    @staticmethod
    def record_outcome(session, operation, agent, namespace):
        state = namespace.get("intake_state", {})
        status = state.get("status", "")
        if status.endswith("_error"):
            message = status.replace("_", " ").capitalize()
        elif status == "urgent_staff_review":
            message = "Urgent staff review requested"
        elif operation in {"Open intake", "New intake / Reset"}:
            message = "OPD registration opened"
        elif status == "intake_complete" and operation in {
            "Submit details", "Submit today's visit", "Retry summary"
        }:
            message = "Visit summary ready"
        elif status == "questionnaire_ready" and operation == "Follow-up selection":
            message = "Medical history ready for review"
        else:
            message = f"{operation} finished"
        session.log(message, agent, patient=True)


notebook_runtime = NotebookRuntime()
