"""Conversational presentation for the Harbor Hospital intake workflow."""

import base64
import html
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from runtime import DOCUMENTATION, MEDICAL_RECORDS, REGISTRATION, IntakeSession, notebook_runtime

ROOT = Path(__file__).parent
DOCUMENT_HEADING = "<strong>Stored patient documents</strong>"
NO_DOCUMENTS = "No stored patient documents are available."
CURRENT_VISIT_HEADING = "<h3>Today’s visit — patient form</h3>"
PRESCRIPTION_GUIDANCE = "Upload your latest prescription showing the patient ID (one PNG/JPEG, maximum 20 MB)."
SUMMARY_HEADING = "<h3>Patient summary</h3>"
SUMMARY_RESULT = "<strong>Patient summary</strong>"
SUMMARY_RATIONALE = "<strong>Reasoning</strong>"
HEADINGS = {
    "<strong>Patient History Assistant — questionnaire progress</strong>":
        "<h3>Medical Records Review</h3>",
}
ACTION_LABELS = {
    "Open intake": "Open OPD Registration",
    "New intake / Reset": "Start Another Patient Visit",
    "Registration selection": "Select registration type",
    "Prescription selection": "Select prescription image",
    "Extract patient ID": "Read Patient ID",
    "Submit prescription": "Retrieve Patient Record",
    "Submit details": "Submit Registration Details",
    "Follow-up selection": "Select visit type",
    "Edit": "Edit History Entry",
    "Save changes": "Save History Entry",
    "Submit form": "Submit Medical History Review",
    "Submit today's visit": "Submit Current Visit Details",
    "Edit today's answers": "Edit Current Visit Details",
    "Retry summary": "Retry Visit Summary",
}
ACTION_DEPARTMENTS = {
    "Follow-up selection": MEDICAL_RECORDS,
    "Edit": MEDICAL_RECORDS,
    "Save changes": MEDICAL_RECORDS,
    "Cancel": MEDICAL_RECORDS,
    "Submit form": MEDICAL_RECORDS,
    "Submit today's visit": DOCUMENTATION,
    "Edit today's answers": DOCUMENTATION,
    "Retry summary": DOCUMENTATION,
}
FIELD_LABELS = {
    "Document:": "Record document",
    "Not present in documents": "Not documented in the available records",
    "Leave blank if not present in documents": "Leave blank if the available records do not document this",
}
SECTION_LABELS = {
    "Record coverage": "Documents Reviewed",
    "Supporting records (original extraction)": "Supporting Records Before Correction",
    "View extraction response": "Patient ID Scan Details",
}
SCREEN_COPY = {
    **HEADINGS,
    "<strong>Today’s visit submitted.</strong>": "<strong>Current visit details submitted.</strong>",
    "Welcome! Please fill in the patient details. * = required": "Enter the patient’s registration details. Fields marked * are required.",
    PRESCRIPTION_GUIDANCE:
        "Upload a recent prescription showing the patient ID (one PNG or JPEG, up to 20 MB).",
    "Reading the patient ID with MedGemma...": "Reading the patient ID from the prescription…",
    "Patient ID extracted. You can submit your prescription.": "Patient ID found. Select Retrieve Patient Record to continue.",
    "The model returned an answer that could not be parsed. No ID was accepted. View the extraction response below.":
        "The patient ID scan could not be read. See Patient ID Scan Details below.",
    "Preparing the questionnaire...": "Preparing the medical history review…",
    "Starting Patient History Assistant automatically…": "Starting medical records review…",
    "Record form submitted. The original extraction and any manual corrections are preserved.":
        "Medical history review submitted. The original entries and corrections are retained.",
    "Save or cancel your open edits before submitting.": "Save or cancel changes to each history entry before submitting.",
    "Records processed. Use Edit to correct any answer, then select Submit form. The form for today’s visit opens next.":
        "Review the medical history entries and correct them as needed. Submit the medical history review to open Current Visit Details.",
    "Questionnaire submitted. Form closed.": "Medical history review complete.",
    "Selecting a department…": "Identifying the appropriate OPD department…",
    "Preparing patient summary…": "Generating the visit summary…",
    "No rationale was returned.": "Summary rationale unavailable.",
}
REFERRAL_MESSAGE = re.compile(
    r"Appointment created for <strong>(.*?)</strong>\.<br>Appointment ID: <strong>(.*?)</strong>",
)
DOWNLOAD_LINK = re.compile(
    r'<a href="data:([^;"]+);base64,([A-Za-z0-9+/=]+)" download="([^"]+)">.*?</a>',
    re.DOTALL,
)

st.set_page_config(page_title="Harbor Hospital | Intake Chat", page_icon="🏥", layout="wide")


def activity_message(message):
    for operation, label in ACTION_LABELS.items():
        for suffix, status in ((" started", "Started"), (" finished", "Completed"), (" failed", "Failed")):
            prefix = operation + suffix
            if message == prefix or message.startswith(prefix + " ("):
                return f"{status} · {label}{message[len(prefix):]}"
    return message


def change(widget, transform=lambda value: value):
    """Send a Streamlit control change to the original ipywidget."""
    setattr(widget, "value", transform(st.session_state[widget.model_id]))


def upload_value(upload):
    if upload is None:
        return ()
    return ({
        "name": upload.name,
        "type": upload.type,
        "size": upload.size,
        "last_modified": datetime.now(timezone.utc),
        "content": memoryview(upload.getvalue()),
    },)


class WidgetRenderer:
    def __init__(self, runtime, session):
        self.runtime = runtime
        self.session = session

    def render(self, widget, *, label=""):
        kind = type(widget).__name__
        key = widget.model_id
        disabled = self.session.busy or getattr(widget, "disabled", False)
        if kind == "VBox":
            self.render_box(widget)
        elif kind == "HBox":
            children = tuple(widget.children)
            if children:
                for column, child in zip(st.columns(len(children)), children):
                    with column:
                        self.render(child)
        elif kind == "HTML":
            self.render_html(widget)
        elif kind == "Label":
            st.text(widget.value)
        elif kind in {"Text", "Textarea"}:
            field = st.text_area if kind == "Textarea" else st.text_input
            if disabled and kind == "Text" and widget.description == "Patient ID:":
                st.text(f"Patient ID  {widget.value or '—'}")
                return
            field(
                widget.description or label or "Response", value=widget.value, key=key,
                disabled=disabled, placeholder=FIELD_LABELS.get(widget.placeholder, widget.placeholder),
                label_visibility="visible" if widget.description or label else "collapsed",
                on_change=change, args=(widget,),
            )
        elif kind == "Button":
            self.render_button(widget, disabled)
        elif kind in {"Dropdown", "Select"}:
            def option_label(index):
                option = widget._options_labels[index]
                return FIELD_LABELS.get(option, option)

            st.selectbox(
                FIELD_LABELS.get(widget.description, widget.description) or label or "History entry",
                options=range(len(widget.options)), index=widget.index, format_func=option_label,
                key=key, disabled=disabled, on_change=self.set_index, args=(widget,),
            )
        elif kind == "FileUpload":
            st.file_uploader(
                "Prescription Image", type=("png", "jpg", "jpeg"),
                disabled=disabled, key=key, on_change=self.set_upload, args=(widget,),
            )
        elif kind == "Accordion":
            for title, child in zip(widget.titles, widget.children):
                with st.expander(SECTION_LABELS.get(title, title)):
                    self.render(child)
        elif kind == "IntProgress":
            st.progress(widget.value / max(1, widget.max), text=f"Medical history fields processed · {widget.value} of {widget.max}")
        elif kind == "Image":
            st.image(bytes(widget.value))
        elif kind == "Video":
            st.video(bytes(widget.value), format=f"video/{widget.format}")
        else:
            raise TypeError(f"Unsupported notebook widget: {kind}")

    def render_box(self, widget):
        children = tuple(widget.children)
        if not children:
            return
        first = getattr(children[0], "value", "")
        section = re.fullmatch(r"<h3>(.*?)</h3>", first) if isinstance(first, str) else None
        if section and widget.layout.border and first not in SCREEN_COPY:
            with st.expander(html.unescape(section[1])):
                self.render_children(children[1:])
            return
        card = bool(widget.layout.border) or first in HEADINGS
        if card:
            with st.container(border=True):
                self.render_children(children)
        else:
            self.render_children(children)

    def render_children(self, children):
        pending_label = ""
        for index, child in enumerate(children):
            if type(child).__name__ == "Label":
                pending_label = child.value
                continue
            if type(child).__name__ == "HTML" and child.value == "Is this visit a follow-up?":
                continue
            if (
                type(child).__name__ == "HTML" and child.value == PRESCRIPTION_GUIDANCE
                and index + 1 < len(children) and type(children[index + 1]).__name__ == "FileUpload"
                and children[index + 1].value
            ):
                continue
            if (
                type(child).__name__ == "HTML" and index + 1 < len(children)
                and type(children[index + 1]).__name__ in {"Textarea", "Select"}
            ):
                question = re.fullmatch(r"<strong>(.*)</strong>", child.value)
                if question:
                    pending_label = html.unescape(question[1])
                    continue
            self.render(child, label=pending_label)
            pending_label = ""

    @staticmethod
    def render_html(widget):
        value = widget.value
        if not value:
            return
        download = DOWNLOAD_LINK.fullmatch(value)
        if download:
            mime, data, name = download.groups()
            filename = html.unescape(name)
            st.download_button(
                f"Download {filename}", base64.b64decode(data), file_name=filename,
                mime=mime, key=widget.model_id, on_click="ignore", icon=":material/download:",
            )
            return
        receipt = re.match(r"^(Patient ID: [^<]+)<br>Thank you! Your latest prescription has been received:", value)
        if receipt:
            st.html(f'<div class="patient-receipt"><strong>{receipt[1]}</strong><span>Prescription received</span></div>')
            if "<br>No patient folder found for ID " in value:
                st.caption("No stored patient record matched this ID.")
            return
        st.html(SCREEN_COPY.get(value, value))

    def render_button(self, widget, disabled):
        title = widget.description
        icons = {
            "Extract patient ID": "document_scanner",
            "New intake / Reset": "restart_alt",
            "Submit prescription": "upload_file",
            "Retry summary": "refresh",
        }
        icon = icons.get(title, "edit" if widget.icon == "pencil" else None)
        if st.button(
            ACTION_LABELS.get(title, title), key=widget.model_id, disabled=disabled,
            icon=f":material/{icon}:" if icon else None,
            type="primary" if widget.button_style == "success" else "secondary",
        ):
            self.runtime.submit(self.session, title, ACTION_DEPARTMENTS.get(title, REGISTRATION), widget.click)
            st.rerun()

    def set_index(self, widget):
        widget.index = st.session_state[widget.model_id]

    def set_upload(self, widget):
        value = upload_value(st.session_state[widget.model_id])
        self.runtime.submit(
            self.session, "Prescription selection", REGISTRATION, lambda: setattr(widget, "value", value),
        )


def render_header():
    st.html("""
    <header class="desk-header">
      <div class="brand">
        <span class="brand-icon" aria-hidden="true"></span>
        <span class="brand-title">Harbor Hospital</span>
      </div>
      <div class="care-mark"><span aria-hidden="true">♥</span> Care &amp; Health</div>
    </header>
    <div class="intro"><p>OUTPATIENT DEPARTMENT</p><h1>Patient intake chat</h1></div>
    """)


def render_log(session):
    events = session.events()
    if not events:
        st.caption("No activity recorded for this visit.")
        return
    rows = []
    for time, agent, message in events:
        rows.append(
            f'<div class="event-row"><span class="event-time">{time}</span>'
            f'<div><span class="event-agent">{html.escape(agent)}</span>'
            f'<div class="event-message">{html.escape(activity_message(message))}</div></div></div>'
        )
    st.html('<div class="event-list">' + "".join(rows) + "</div>")


def encounter_panels(children):
    """Route the notebook's encounter widgets to the registration, documents, and summary panels."""
    visit, documents, summary, rationale = [], [], [], []
    widgets = iter(children)
    for widget in widgets:
        if type(widget).__name__ == "HTML":
            if widget.value == SUMMARY_HEADING:
                message = next(widgets, None)
                if message is not None:
                    summary.append(message)
            elif widget.value == NO_DOCUMENTS:
                documents.append(widget)
            else:
                visit.append(widget)
        elif type(widget).__name__ == "VBox":
            parts = tuple(widget.children)
            first = getattr(parts[0], "value", None) if parts else None
            if first == DOCUMENT_HEADING:
                documents.extend(parts[1:])
            elif first in (SUMMARY_HEADING, SUMMARY_RESULT):
                summary.extend(parts[1:])
            elif first == SUMMARY_RATIONALE:
                rationale.extend(parts[1:])
            elif parts and type(parts[0]).__name__ == "VBox":
                _, _, nested_summary, nested_rationale = encounter_panels(parts)
                if nested_summary or nested_rationale:
                    summary.extend(nested_summary)
                    rationale.extend(nested_rationale)
                else:
                    visit.append(widget)
            elif parts:
                visit.append(widget)
        else:
            visit.append(widget)
    return visit, documents, summary, rationale


def split_current_visit(visit):
    for index, widget in enumerate(visit):
        # Editing a submitted visit wraps the new form in the original container.
        while type(widget).__name__ == "VBox" and widget.children:
            children = tuple(widget.children)
            if getattr(children[0], "value", None) == CURRENT_VISIT_HEADING:
                return visit[:index] + visit[index + 1:], widget
            if len(children) != 1:
                break
            widget = children[0]
    return visit, None


def split_referral(visit):
    for index, widget in enumerate(visit):
        if type(widget).__name__ == "VBox":
            children = tuple(widget.children)
            if len(children) != 1:
                continue
            widget = children[0]
        if type(widget).__name__ == "HTML":
            match = REFERRAL_MESSAGE.fullmatch(widget.value)
            if match:
                return visit[:index] + visit[index + 1:], tuple(map(html.unescape, match.groups()))
    return visit, None


AGENTS = {
    REGISTRATION: ("Cove", "🛎️"),
    MEDICAL_RECORDS: ("Atlas", "📚"),
    DOCUMENTATION: ("Scribe", "📋"),
}
PATIENT = "Patient"
VISIT_LABELS = {"Yes": "Follow-up visit", "No": "New consultation"}
PATIENT_LABELS = {"Yes": "Existing patient", "No": "New patient"}


class Conversation:
    """Keep the transcript separate from the notebook's clinical state."""

    def __init__(self, case_number):
        self.case_number = case_number
        self.turns = {"registration": [], "followup": [], "visit": []}
        self.form_positions = {}

    def answer(self, stage, agent, question, answer):
        self.turns[stage].extend(((agent, question), (PATIENT, answer)))


@contextmanager
def message(speaker):
    name, avatar = AGENTS.get(speaker, (PATIENT, "👤"))
    with st.chat_message(name, avatar=avatar):
        style = " patient-speaker" if speaker == PATIENT else ""
        st.html(f'<div class="chat-speaker{style}">{name}</div>')
        yield


def render_turn(speaker, text):
    with message(speaker):
        st.html(f'<div class="chat-text">{html.escape(text)}</div>')


def render_transcript(chat, stage):
    for speaker, text in chat.turns[stage]:
        render_turn(speaker, text)


def select_option(renderer, chat, widget, question, labels, operation, agent):
    if widget.value is not None:
        return
    with message(agent):
        st.write(question)
        with st.container(horizontal=True):
            for value, label in labels.items():
                if st.button(label, key=f"{widget.model_id}-{value}", disabled=renderer.session.busy):
                    stage = "followup" if operation == "Follow-up selection" else "registration"
                    chat.answer(stage, agent, question, label)
                    renderer.runtime.submit(
                        renderer.session, operation, agent, lambda: setattr(widget, "value", value),
                    )
                    st.rerun()


def form_fields(container):
    """Read a text field and its preceding label from the notebook widget tree."""
    fields = []
    children = tuple(container.children)
    for label, field in zip(children, children[1:]):
        if type(field).__name__ not in {"Text", "Textarea"}:
            continue
        if type(label).__name__ == "Label":
            question = label.value
        else:
            question = html.unescape(re.sub(r"</?strong>", "", label.value))
        fields.append((question, field))
    return fields


def ask_form(renderer, chat, container, *, agent, optional):
    fields = form_fields(container)
    key = container.model_id
    position = chat.form_positions.get(key, 0)
    if position == len(fields):
        feedback, submit = tuple(container.children)[-2:]
        if optional:
            renderer.render(feedback)
        with message(agent):
            with st.container(horizontal=True):
                renderer.render(submit)
                if st.button("Revise answers", key=f"{key}-revise", disabled=renderer.session.busy):
                    chat.form_positions[key] = 0
                    st.rerun()
        return

    question, field = fields[position]
    with message(agent):
        st.write(question)
        if field.value:
            st.html(f'<div class="chat-text current-value">Current answer · {html.escape(field.value)}</div>')
        if optional:
            st.caption("Optional")
        answer = st.chat_input(
            field.placeholder or "Type your answer", key=f"answer-{key}-{position}",
            disabled=renderer.session.busy,
        )
        with st.container(horizontal=True):
            keep = bool(field.value) and st.button(
                "Keep current answer", key=f"{key}-keep-{position}", disabled=renderer.session.busy,
            )
            skip = optional and st.button(
                "Skip question", key=f"{key}-skip-{position}", disabled=renderer.session.busy,
            )
        if keep or skip or answer is not None:
            if not keep:
                field.value = "" if skip else answer
            chat.answer("visit" if optional else "registration", agent, question, "Skipped" if skip else field.value)
            chat.form_positions[key] = position + 1
            st.rerun()


def patient_type_prompt(renderer, chat, choice, branch, has_visit):
    if choice.value is None:
        select_option(
            renderer, chat, choice, "Have you visited Harbor Hospital before?",
            PATIENT_LABELS, "Registration selection", REGISTRATION,
        )
    elif choice.value == "Yes" and not has_visit:
        with message(REGISTRATION):
            renderer.render(branch)
    elif choice.value == "No" and branch.children and not has_visit:
        ask_form(renderer, chat, branch, agent=REGISTRATION, optional=False)


def render_encounter(renderer, chat, visit, editor, summary, rationale):
    followup = next((widget for widget in visit if type(widget).__name__ == "ToggleButtons"), None)
    submitted_visit = []
    for widget in visit:
        if widget is followup:
            continue
        if type(widget).__name__ == "HTML" and widget.value == "Is this visit a follow-up?":
            continue
        if type(widget).__name__ == "VBox" and not widget.children:
            continue
        parts = getattr(widget, "children", ())
        heading = getattr(parts[0], "value", "") if parts else ""
        agent = MEDICAL_RECORDS if heading in HEADINGS else REGISTRATION
        if heading == "<strong>Today’s visit submitted.</strong>":
            submitted_visit.append(widget)
            continue
        with message(agent):
            renderer.render(widget)
    if followup is not None:
        render_transcript(chat, "followup")
        select_option(
            renderer, chat, followup, "Is this a follow-up visit?",
            VISIT_LABELS, "Follow-up selection", REGISTRATION,
        )
    render_transcript(chat, "visit")
    for widget in submitted_visit:
        with message(DOCUMENTATION):
            renderer.render(widget)
    if editor is not None:
        ask_form(renderer, chat, editor, agent=DOCUMENTATION, optional=True)
    if summary or rationale:
        with message(DOCUMENTATION):
            st.markdown("**Visit summary**")
            st.caption("AI-generated")
            renderer.render_children(summary)
            if rationale:
                with st.expander("Summary rationale"):
                    renderer.render_children(rationale)


def render_sidebar(renderer, documents, referral):
    with st.container(border=True, key="chat-sidebar"):
        st.subheader("Intake team")
        for name, icon in AGENTS.values():
            role = {"Cove": "Registration", "Atlas": "Medical records", "Scribe": "Visit documentation"}[name]
            st.html(f'<div class="team-member"><span aria-hidden="true">{icon}</span>'
                    f'<div><strong>{name}</strong><small>{role}</small></div></div>')
        if referral:
            department, reference = referral
            st.divider()
            st.markdown("**Department referral**")
            st.text(department)
            st.caption(f"Reference {reference}")
    records_panel = st.expander("Patient record documents", key="chat-records", on_change="rerun")
    if records_panel.open:
        with records_panel:
            if documents:
                renderer.render_children(documents)
            else:
                st.caption("Available records appear after patient lookup.")
    activity_panel = st.expander("System activity", key="chat-activity", on_change="rerun")
    if activity_panel.open:
        with activity_panel:
            st.caption("Current encounter · India Standard Time")
            render_log(renderer.session)


def main():
    st.html(ROOT / "styles.css")
    render_header()
    if "intake" not in st.session_state:
        st.session_state.intake = IntakeSession()
    session = st.session_state.intake
    if "conversation" not in st.session_state or st.session_state.conversation.case_number != session.case_number:
        st.session_state.conversation = Conversation(session.case_number)
    chat = st.session_state.conversation
    polling = session.busy

    @st.fragment(run_every=0.75 if polling else None)
    def desk():
        if polling != session.busy:
            st.rerun()
        screen = session.globals.get("screen")
        controls = tuple(screen.children) if screen is not None else ()
        result = tuple(controls[3].children) if controls else ()
        visit, documents, summary, rationale = encounter_panels(result)
        visit, referral = split_referral(visit)
        visit, editor = split_current_visit(visit)
        renderer = WidgetRenderer(notebook_runtime, session)
        thread, sidebar = st.columns([2.3, 1], gap="medium")
        with thread, st.container(border=True, key="conversation"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown("**Intake conversation**")
                if controls:
                    renderer.render(controls[4])
            with st.container(key="chat-transcript"):
                render_turn(REGISTRATION, "Welcome to Harbor Hospital. I’m Cove, the registration assistant.")
                render_transcript(chat, "registration")
                if session.error:
                    st.error(session.error)
                if not controls:
                    with message(REGISTRATION):
                        if st.button("Start intake", type="primary", icon=":material/forum:", disabled=session.busy):
                            notebook_runtime.submit(session, "Open intake", REGISTRATION)
                            st.rerun()
                else:
                    _, choice, branch, _, _ = controls
                    has_prescription = any(type(widget).__name__ == "ToggleButtons" for widget in visit)
                    patient_type_prompt(renderer, chat, choice, branch, bool(referral) or has_prescription)
                    render_encounter(renderer, chat, visit, editor, summary, rationale)
                if session.busy:
                    operation = ACTION_LABELS.get(session.operation, session.operation)
                    agent = ACTION_DEPARTMENTS.get(session.operation, REGISTRATION)
                    with message(agent):
                        st.status(operation, state="running", expanded=False)
        with sidebar:
            render_sidebar(renderer, documents, referral)

    desk()


if __name__ == "__main__":
    main()
