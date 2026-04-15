"""Tk desktop application for NeuroGaze."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from src.profile_store import AppProfile, ProfileStore
from src.reporting import export_session_report
from src.runtime import NeuroGazeRuntime, RuntimeConfig, format_duration, load_history_snapshot


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILE_STORE_PATH = PROJECT_ROOT / "data" / "app_profiles.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
PALETTE = {
    "bg": "#f4efe6",
    "panel": "#fffaf1",
    "ink": "#1f2a30",
    "muted": "#6a737d",
    "accent": "#0d6e6e",
    "accent_soft": "#d7efee",
    "warning": "#f28c28",
    "warning_soft": "#fde3c2",
    "line": "#d8d1c4",
    "danger": "#c55642",
    "chart_bg": "#faf6ef",
}


class NeuroGazeApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("NeuroGaze Studio")
        self.root.geometry("1460x900")
        self.root.minsize(1220, 780)
        self.root.configure(bg=PALETTE["bg"])
        self.runtime = NeuroGazeRuntime()
        self.profile_store = ProfileStore(PROFILE_STORE_PATH)
        self._preview_image = None
        self._last_history_refresh = 0.0
        self._build_style()
        self._build_layout()
        self._refresh_profile_choices()
        self._restore_last_session()
        self._refresh_history_panel()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(150, self._refresh_ui)

    def _build_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Focus.Horizontal.TProgressbar",
            troughcolor=PALETTE["accent_soft"],
            background=PALETTE["accent"],
            bordercolor=PALETTE["accent_soft"],
            lightcolor=PALETTE["accent"],
            darkcolor=PALETTE["accent"],
        )
        style.configure(
            "Fatigue.Horizontal.TProgressbar",
            troughcolor=PALETTE["warning_soft"],
            background=PALETTE["warning"],
            bordercolor=PALETTE["warning_soft"],
            lightcolor=PALETTE["warning"],
            darkcolor=PALETTE["warning"],
        )

    def _build_layout(self) -> None:
        self.status_var = tk.StringVar(value="Ready")
        self.helper_var = tk.StringVar(value="Start a session to open the camera feed inside the app.")
        self.alert_var = tk.StringVar(value="Live alerts will appear here once tracking starts.")
        self.profile_name_var = tk.StringVar(value="Focus Lab")
        self.fps_var = tk.StringVar(value="0.0")
        self.faces_var = tk.StringVar(value="0")
        self.emotion_var = tk.StringVar(value="neutral")
        self.dominant_emotion_var = tk.StringVar(value="neutral")
        self.gesture_var = tk.StringVar(value="none")
        self.records_var = tk.StringVar(value="0")
        self.duration_var = tk.StringVar(value="00:00")
        self.blinks_var = tk.StringVar(value="0")
        self.winks_var = tk.StringVar(value="0")
        self.pupil_var = tk.StringVar(value="0.000")
        self.attention_var = tk.StringVar(value="Waiting")
        self.tracker_var = tk.StringVar(value="idle")
        self.camera_var = tk.StringVar(value="idle")
        self.focus_value_var = tk.StringVar(value="0")
        self.fatigue_value_var = tk.StringVar(value="0")
        self.camera_index_var = tk.StringVar(value="0")
        self.screen_width_var = tk.StringVar(value="1920")
        self.screen_height_var = tk.StringVar(value="1080")
        self.use_calibration_var = tk.BooleanVar(value=True)

        shell = tk.Frame(self.root, bg=PALETTE["bg"])
        shell.pack(fill="both", expand=True, padx=18, pady=18)
        shell.grid_columnconfigure(0, weight=3)
        shell.grid_columnconfigure(1, weight=2)
        shell.grid_rowconfigure(1, weight=1)

        header = tk.Frame(shell, bg=PALETTE["bg"])
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        header.grid_columnconfigure(0, weight=1)

        tk.Label(
            header,
            text="NeuroGaze Studio",
            font=("Segoe UI Semibold", 24),
            fg=PALETTE["ink"],
            bg=PALETTE["bg"],
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            header,
            text="Desktop control room for live gaze tracking, calibration, analytics, profiles, and session reports.",
            font=("Segoe UI", 11),
            fg=PALETTE["muted"],
            bg=PALETTE["bg"],
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.status_chip = tk.Label(
            header,
            textvariable=self.status_var,
            font=("Segoe UI Semibold", 11),
            fg=PALETTE["accent"],
            bg=PALETTE["accent_soft"],
            padx=14,
            pady=8,
        )
        self.status_chip.grid(row=0, column=1, rowspan=2, sticky="e")

        preview_card = self._card(shell, row=1, column=0, padx=(0, 12))
        preview_card.grid_rowconfigure(1, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)
        tk.Label(
            preview_card,
            text="Live Studio",
            font=("Segoe UI Semibold", 18),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            preview_card,
            textvariable=self.helper_var,
            font=("Segoe UI", 10),
            fg=PALETTE["muted"],
            bg=PALETTE["panel"],
            wraplength=760,
            justify="left",
        ).grid(row=0, column=1, sticky="e")
        self.preview_label = tk.Label(
            preview_card,
            text="Start a session to see the live camera preview.",
            font=("Segoe UI", 14),
            fg=PALETTE["muted"],
            bg="#f7f2e8",
            bd=0,
            relief="flat",
            width=72,
            height=28,
            compound="center",
        )
        self.preview_label.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(14, 0))

        right_col = tk.Frame(shell, bg=PALETTE["bg"])
        right_col.grid(row=1, column=1, sticky="nsew")
        right_col.grid_rowconfigure(1, weight=1)
        right_col.grid_rowconfigure(2, weight=1)
        right_col.grid_columnconfigure(0, weight=1)

        controls_card = self._card(right_col, row=0, column=0, pady=(0, 12))
        controls_card.grid_columnconfigure(0, weight=1)
        self._build_controls(controls_card)

        analytics_card = self._card(right_col, row=1, column=0, pady=(0, 12))
        analytics_card.grid_columnconfigure(0, weight=1)
        analytics_card.grid_columnconfigure(1, weight=1)
        self._build_analytics(analytics_card)

        history_card = self._card(right_col, row=2, column=0)
        history_card.grid_columnconfigure(0, weight=1)
        history_card.grid_columnconfigure(1, weight=1)
        history_card.grid_rowconfigure(1, weight=1)
        self._build_history(history_card)

    def _card(self, parent: tk.Widget, row: int, column: int, **grid_kwargs) -> tk.Frame:
        frame = tk.Frame(
            parent,
            bg=PALETTE["panel"],
            highlightbackground=PALETTE["line"],
            highlightthickness=1,
            bd=0,
            padx=16,
            pady=16,
        )
        frame.grid(row=row, column=column, sticky="nsew", **grid_kwargs)
        return frame

    def _build_controls(self, parent: tk.Frame) -> None:
        tk.Label(
            parent,
            text="Profiles And Controls",
            font=("Segoe UI Semibold", 18),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            parent,
            text="Save camera setups, start sessions, export reports, and open telemetry outputs.",
            font=("Segoe UI", 10),
            fg=PALETTE["muted"],
            bg=PALETTE["panel"],
        ).grid(row=1, column=0, sticky="w", pady=(4, 14))

        profile_row = tk.Frame(parent, bg=PALETTE["panel"])
        profile_row.grid(row=2, column=0, sticky="ew")
        profile_row.grid_columnconfigure(1, weight=1)
        tk.Label(
            profile_row,
            text="Profile",
            font=("Segoe UI", 10),
            fg=PALETTE["muted"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.profile_combo = ttk.Combobox(profile_row, textvariable=self.profile_name_var, state="normal")
        self.profile_combo.grid(row=0, column=1, sticky="ew")

        profile_actions = tk.Frame(parent, bg=PALETTE["panel"])
        profile_actions.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self._button(profile_actions, "Save Profile", self.save_profile, PALETTE["accent"], 0)
        self._button(profile_actions, "Load Profile", self.load_selected_profile, "#3b7f9f", 1)
        self._button(profile_actions, "Delete Profile", self.delete_selected_profile, PALETTE["danger"], 2)

        actions = tk.Frame(parent, bg=PALETTE["panel"])
        actions.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        self._button(actions, "Start Session", self.start_session, PALETTE["accent"], 0)
        self._button(actions, "Stop Session", self.stop_session, PALETTE["warning"], 1)
        self._button(actions, "Launch Calibration", self.launch_calibration, PALETTE["ink"], 2)

        settings = tk.Frame(parent, bg=PALETTE["panel"])
        settings.grid(row=5, column=0, sticky="ew", pady=(16, 8))
        settings.grid_columnconfigure(0, weight=1)
        settings.grid_columnconfigure(1, weight=1)
        settings.grid_columnconfigure(2, weight=1)
        self._labeled_entry(settings, "Camera Index", self.camera_index_var, 0)
        self._labeled_entry(settings, "Screen Width", self.screen_width_var, 1)
        self._labeled_entry(settings, "Screen Height", self.screen_height_var, 2)

        calibration_row = tk.Frame(parent, bg=PALETTE["panel"])
        calibration_row.grid(row=6, column=0, sticky="ew", pady=(8, 0))
        tk.Checkbutton(
            calibration_row,
            text="Use saved calibration matrix",
            variable=self.use_calibration_var,
            font=("Segoe UI", 10),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
            activebackground=PALETTE["panel"],
            selectcolor=PALETTE["panel"],
        ).pack(side="left")

        exports = tk.Frame(parent, bg=PALETTE["panel"])
        exports.grid(row=7, column=0, sticky="ew", pady=(16, 0))
        self._button(exports, "Open CSV", lambda: self.open_path(PROJECT_ROOT / "session_data.csv"), "#3b7f9f", 0)
        self._button(exports, "Open SQLite", lambda: self.open_path(PROJECT_ROOT / "session_data.sqlite"), "#3b7f9f", 1)
        self._button(exports, "Export Report", self.export_report, "#4b6587", 2)
        self._button(exports, "Open Folder", lambda: self.open_path(PROJECT_ROOT), "#3b7f9f", 3)

    def _button(self, parent: tk.Widget, text: str, command, color: str, column: int) -> None:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI Semibold", 10),
            fg="white",
            bg=color,
            activebackground=color,
            activeforeground="white",
            bd=0,
            padx=12,
            pady=10,
            cursor="hand2",
        )
        button.grid(row=0, column=column, sticky="ew", padx=(0, 8 if column < 3 else 0))
        parent.grid_columnconfigure(column, weight=1)

    def _labeled_entry(self, parent: tk.Frame, label: str, variable: tk.StringVar, column: int) -> None:
        block = tk.Frame(parent, bg=PALETTE["panel"])
        block.grid(row=0, column=column, sticky="ew", padx=(0, 12 if column < 2 else 0))
        tk.Label(
            block,
            text=label,
            font=("Segoe UI", 10),
            fg=PALETTE["muted"],
            bg=PALETTE["panel"],
        ).pack(anchor="w")
        tk.Entry(
            block,
            textvariable=variable,
            font=("Segoe UI", 11),
            fg=PALETTE["ink"],
            bg="white",
            relief="solid",
            highlightthickness=1,
            highlightbackground=PALETTE["line"],
            bd=0,
        ).pack(fill="x", pady=(6, 0))

    def _build_analytics(self, parent: tk.Frame) -> None:
        tk.Label(
            parent,
            text="Live Analytics",
            font=("Segoe UI Semibold", 18),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            parent,
            textvariable=self.attention_var,
            font=("Segoe UI Semibold", 12),
            fg=PALETTE["accent"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=1, sticky="e")

        self.alert_badge = tk.Label(
            parent,
            textvariable=self.alert_var,
            font=("Segoe UI", 10),
            fg=PALETTE["accent"],
            bg=PALETTE["accent_soft"],
            padx=10,
            pady=8,
            anchor="w",
            justify="left",
            wraplength=410,
        )
        self.alert_badge.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 0))

        tk.Label(parent, text="Focus Score", font=("Segoe UI", 10), fg=PALETTE["muted"], bg=PALETTE["panel"]).grid(
            row=2, column=0, sticky="w", pady=(14, 4)
        )
        tk.Label(
            parent,
            textvariable=self.focus_value_var,
            font=("Segoe UI Semibold", 11),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=2, column=1, sticky="e", pady=(14, 4))
        self.focus_bar = ttk.Progressbar(parent, maximum=100, style="Focus.Horizontal.TProgressbar")
        self.focus_bar.grid(row=3, column=0, columnspan=2, sticky="ew")

        tk.Label(parent, text="Fatigue Risk", font=("Segoe UI", 10), fg=PALETTE["muted"], bg=PALETTE["panel"]).grid(
            row=4, column=0, sticky="w", pady=(12, 4)
        )
        tk.Label(
            parent,
            textvariable=self.fatigue_value_var,
            font=("Segoe UI Semibold", 11),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=4, column=1, sticky="e", pady=(12, 4))
        self.fatigue_bar = ttk.Progressbar(parent, maximum=100, style="Fatigue.Horizontal.TProgressbar")
        self.fatigue_bar.grid(row=5, column=0, columnspan=2, sticky="ew")

        tk.Label(
            parent,
            text="Rolling Session Trends",
            font=("Segoe UI Semibold", 12),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(14, 6))

        self.trend_canvas = tk.Canvas(
            parent,
            height=126,
            bg=PALETTE["chart_bg"],
            bd=0,
            highlightthickness=1,
            highlightbackground=PALETTE["line"],
        )
        self.trend_canvas.grid(row=7, column=0, columnspan=2, sticky="ew")

        metrics = [
            ("FPS", self.fps_var),
            ("Faces", self.faces_var),
            ("Emotion", self.emotion_var),
            ("Dominant Emotion", self.dominant_emotion_var),
            ("Gesture", self.gesture_var),
            ("Records", self.records_var),
            ("Duration", self.duration_var),
            ("Blinks", self.blinks_var),
            ("Winks", self.winks_var),
            ("Pupil", self.pupil_var),
            ("Tracker", self.tracker_var),
            ("Camera", self.camera_var),
        ]
        start_row = 8
        for offset, (label, variable) in enumerate(metrics):
            row = start_row + offset // 2
            column = offset % 2
            block = tk.Frame(parent, bg=PALETTE["panel"])
            block.grid(row=row, column=column, sticky="ew", padx=(0, 12 if column == 0 else 0), pady=(12, 0))
            tk.Label(
                block,
                text=label,
                font=("Segoe UI", 10),
                fg=PALETTE["muted"],
                bg=PALETTE["panel"],
            ).pack(anchor="w")
            tk.Label(
                block,
                textvariable=variable,
                font=("Segoe UI Semibold", 11),
                fg=PALETTE["ink"],
                bg=PALETTE["panel"],
                wraplength=190,
                justify="left",
            ).pack(anchor="w", pady=(3, 0))

    def _build_history(self, parent: tk.Frame) -> None:
        tk.Label(
            parent,
            text="Recent Events",
            font=("Segoe UI Semibold", 18),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            parent,
            text="Session History",
            font=("Segoe UI Semibold", 18),
            fg=PALETTE["ink"],
            bg=PALETTE["panel"],
        ).grid(row=0, column=1, sticky="w", padx=(14, 0))

        self.events_listbox = tk.Listbox(
            parent,
            font=("Consolas", 10),
            fg=PALETTE["ink"],
            bg="#faf6ef",
            bd=0,
            highlightthickness=1,
            highlightbackground=PALETTE["line"],
            activestyle="none",
        )
        self.events_listbox.grid(row=1, column=0, sticky="nsew", pady=(12, 0), padx=(0, 8))

        self.history_text = tk.Text(
            parent,
            font=("Consolas", 10),
            fg=PALETTE["ink"],
            bg="#faf6ef",
            bd=0,
            highlightthickness=1,
            highlightbackground=PALETTE["line"],
            wrap="word",
        )
        self.history_text.grid(row=1, column=1, sticky="nsew", pady=(12, 0), padx=(8, 0))
        self.history_text.configure(state="disabled")

    def _collect_profile(self, notify_errors: bool = False) -> AppProfile | None:
        try:
            camera_index = int(self.camera_index_var.get())
            screen_width = int(self.screen_width_var.get())
            screen_height = int(self.screen_height_var.get())
        except ValueError:
            if notify_errors:
                messagebox.showerror(
                    "Invalid settings",
                    "Camera index and screen dimensions must be whole numbers.",
                )
            return None
        name = self.profile_name_var.get().strip() or "Focus Lab"
        return AppProfile(
            name=name,
            camera_index=camera_index,
            screen_width=screen_width,
            screen_height=screen_height,
            use_calibration=self.use_calibration_var.get(),
            calibration_file=str(PROJECT_ROOT / "calibration_matrix.json"),
        )

    def _apply_profile(self, profile: AppProfile) -> None:
        self.profile_name_var.set(profile.name)
        self.camera_index_var.set(str(profile.camera_index))
        self.screen_width_var.set(str(profile.screen_width))
        self.screen_height_var.set(str(profile.screen_height))
        self.use_calibration_var.set(profile.use_calibration)

    def _refresh_profile_choices(self) -> None:
        self.profile_combo["values"] = [profile.name for profile in self.profile_store.list_profiles()]

    def _restore_last_session(self) -> None:
        restored = self.profile_store.load_last_session()
        if restored is not None:
            self._apply_profile(restored)
            self.helper_var.set("Restored the last-used session settings.")

    def _persist_current_settings(self) -> None:
        profile = self._collect_profile(notify_errors=False)
        if profile is not None:
            self.profile_store.save_last_session(profile)

    def save_profile(self) -> None:
        profile = self._collect_profile(notify_errors=True)
        if profile is None:
            return
        self.profile_store.save_profile(profile)
        self.profile_store.save_last_session(profile)
        self._refresh_profile_choices()
        self.helper_var.set(f"Saved profile '{profile.name}'.")

    def load_selected_profile(self) -> None:
        name = self.profile_name_var.get().strip()
        if not name:
            messagebox.showinfo("Load Profile", "Type or choose a profile name first.")
            return
        profile = self.profile_store.get_profile(name)
        if profile is None:
            messagebox.showinfo("Load Profile", f"No saved profile named '{name}' was found.")
            return
        self._apply_profile(profile)
        self.profile_store.mark_last_used(profile.name)
        self.profile_store.save_last_session(profile)
        self.helper_var.set(f"Loaded profile '{profile.name}'.")

    def delete_selected_profile(self) -> None:
        name = self.profile_name_var.get().strip()
        if not name:
            messagebox.showinfo("Delete Profile", "Choose a profile name to delete.")
            return
        if self.profile_store.get_profile(name) is None:
            messagebox.showinfo("Delete Profile", f"No saved profile named '{name}' exists.")
            return
        self.profile_store.delete_profile(name)
        self._refresh_profile_choices()
        self.helper_var.set(f"Deleted profile '{name}'.")

    def _runtime_config_from_profile(self, profile: AppProfile) -> RuntimeConfig:
        return RuntimeConfig(
            camera_index=profile.camera_index,
            screen_width=profile.screen_width,
            screen_height=profile.screen_height,
            calibration_file=profile.calibration_file,
            use_calibration=profile.use_calibration,
            csv_path=str(PROJECT_ROOT / "session_data.csv"),
            sqlite_path=str(PROJECT_ROOT / "session_data.sqlite"),
        )

    def start_session(self) -> None:
        if self.runtime.is_running:
            self.helper_var.set("A session is already running.")
            return
        profile = self._collect_profile(notify_errors=True)
        if profile is None:
            return
        self.profile_store.save_last_session(profile)
        if self.profile_store.get_profile(profile.name) is not None:
            self.profile_store.mark_last_used(profile.name)
        if self.runtime.start(self._runtime_config_from_profile(profile)):
            mode = "saved calibration" if profile.use_calibration else "raw screen mapping"
            self.helper_var.set(f"Session started with {mode} using profile '{profile.name}'.")

    def stop_session(self) -> None:
        self.runtime.stop()
        self._persist_current_settings()
        self.helper_var.set("Session stopped. Export a report if you want a saved summary.")

    def launch_calibration(self) -> None:
        if self.runtime.is_running:
            messagebox.showinfo("Stop Session First", "Stop the live session before opening calibration.")
            return
        profile = self._collect_profile(notify_errors=True)
        if profile is None:
            return
        subprocess.Popen(
            [
                sys.executable,
                "calibration.py",
                "--screen-width",
                str(profile.screen_width),
                "--screen-height",
                str(profile.screen_height),
            ],
            cwd=PROJECT_ROOT,
        )
        self._persist_current_settings()
        self.helper_var.set("Calibration window launched. Finish it, then start the session again.")

    def export_report(self) -> None:
        profile = self._collect_profile(notify_errors=False) or AppProfile(name="Current Session")
        snapshot = self.runtime.snapshot()
        history = load_history_snapshot(str(PROJECT_ROOT / "session_data.sqlite"))
        json_path, markdown_path = export_session_report(REPORTS_DIR, profile, snapshot, history)
        self.helper_var.set(f"Session report exported to {markdown_path.name}.")
        messagebox.showinfo(
            "Report Exported",
            f"Created:\n{markdown_path}\n{json_path}",
        )

    def open_path(self, path: Path) -> None:
        if not path.exists():
            messagebox.showinfo("Not available yet", f"{path.name} does not exist yet.")
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(path)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["open", str(path)])
        except OSError as exc:
            messagebox.showerror("Open failed", str(exc))

    def _refresh_ui(self) -> None:
        snapshot = self.runtime.snapshot()
        self.status_var.set(snapshot.status if not snapshot.error else f"{snapshot.status}: {snapshot.error}")
        self._update_status_chip(snapshot.error, snapshot.running)
        self._update_alert_badge(snapshot.attention_alert)
        self.fps_var.set(f"{snapshot.fps:.1f}")
        self.faces_var.set(str(snapshot.face_count))
        self.emotion_var.set(f"{snapshot.emotion} ({snapshot.emotion_conf:.2f})")
        self.dominant_emotion_var.set(snapshot.dominant_emotion)
        self.gesture_var.set(snapshot.gesture)
        self.records_var.set(str(snapshot.session_records))
        self.duration_var.set(format_duration(snapshot.session_duration_seconds))
        self.blinks_var.set(str(snapshot.blink_count))
        self.winks_var.set(str(snapshot.wink_count))
        self.pupil_var.set(f"{snapshot.pupil_size:.3f}")
        self.attention_var.set(snapshot.attention_state)
        self.alert_var.set(snapshot.attention_alert)
        self.tracker_var.set(snapshot.tracker_backend)
        self.camera_var.set(snapshot.camera_backend)
        self.focus_value_var.set(f"{snapshot.focus_score:.0f}")
        self.fatigue_value_var.set(f"{snapshot.fatigue_score:.0f}")
        self.focus_bar["value"] = snapshot.focus_score
        self.fatigue_bar["value"] = snapshot.fatigue_score
        self._update_preview(snapshot.preview_image_b64)
        self._replace_listbox(
            self.events_listbox,
            snapshot.recent_events or ("Waiting for session events.",),
        )
        self._draw_trend_chart(snapshot.focus_trend, snapshot.fatigue_trend)

        now = time.monotonic()
        if now - self._last_history_refresh >= 2.5:
            self._refresh_history_panel()
            self._last_history_refresh = now
        self.root.after(150, self._refresh_ui)

    def _update_status_chip(self, has_error: bool, running: bool) -> None:
        if has_error:
            fg = PALETTE["danger"]
            bg = "#f8d7d1"
        elif running:
            fg = PALETTE["accent"]
            bg = PALETTE["accent_soft"]
        else:
            fg = PALETTE["warning"]
            bg = PALETTE["warning_soft"]
        self.status_chip.configure(fg=fg, bg=bg)

    def _update_alert_badge(self, alert_text: str) -> None:
        lowered = alert_text.lower()
        if "high fatigue" in lowered or "no face" in lowered:
            fg = PALETTE["danger"]
            bg = "#f8d7d1"
        elif "low" in lowered or "multiple faces" in lowered or "dropping" in lowered:
            fg = PALETTE["warning"]
            bg = PALETTE["warning_soft"]
        else:
            fg = PALETTE["accent"]
            bg = PALETTE["accent_soft"]
        self.alert_badge.configure(fg=fg, bg=bg)

    def _update_preview(self, image_b64: str | None) -> None:
        if not image_b64:
            self.preview_label.configure(image="", text="Start a session to see the live camera preview.")
            self._preview_image = None
            return
        try:
            image = tk.PhotoImage(data=image_b64)
        except tk.TclError:
            self.preview_label.configure(image="", text="Preview unavailable. Session is still running.")
            self._preview_image = None
            return
        self._preview_image = image
        self.preview_label.configure(image=image, text="")

    def _replace_listbox(self, listbox: tk.Listbox, rows: tuple[str, ...]) -> None:
        listbox.delete(0, tk.END)
        for row in rows:
            listbox.insert(tk.END, row)

    def _draw_trend_chart(self, focus_values: tuple[float, ...], fatigue_values: tuple[float, ...]) -> None:
        canvas = self.trend_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 420)
        height = max(canvas.winfo_height(), 126)
        margin = 14
        canvas.create_rectangle(0, 0, width, height, fill=PALETTE["chart_bg"], outline=PALETTE["line"])
        for step in range(1, 4):
            y = margin + (height - margin * 2) * step / 4.0
            canvas.create_line(margin, y, width - margin, y, fill="#e8e1d6")
        if not focus_values and not fatigue_values:
            canvas.create_text(
                width / 2,
                height / 2,
                text="Start a session to draw focus and fatigue trends.",
                fill=PALETTE["muted"],
                font=("Segoe UI", 10),
            )
            return
        self._draw_series(canvas, focus_values, width, height, margin, PALETTE["accent"])
        self._draw_series(canvas, fatigue_values, width, height, margin, PALETTE["warning"])
        canvas.create_text(margin + 54, margin - 2, text="Focus", fill=PALETTE["accent"], font=("Segoe UI", 9))
        canvas.create_text(margin + 112, margin - 2, text="Fatigue", fill=PALETTE["warning"], font=("Segoe UI", 9))

    def _draw_series(
        self,
        canvas: tk.Canvas,
        values: tuple[float, ...],
        width: int,
        height: int,
        margin: int,
        color: str,
    ) -> None:
        if len(values) < 2:
            if values:
                x = width - margin
                y = height - margin - (values[-1] / 100.0) * (height - margin * 2)
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline=color)
            return
        usable_width = max(width - margin * 2, 1)
        usable_height = max(height - margin * 2, 1)
        points = []
        for index, value in enumerate(values):
            x = margin + usable_width * (index / max(len(values) - 1, 1))
            y = height - margin - (max(0.0, min(100.0, value)) / 100.0) * usable_height
            points.extend([x, y])
        canvas.create_line(*points, fill=color, width=2.5, smooth=True)

    def _refresh_history_panel(self) -> None:
        history = load_history_snapshot(str(PROJECT_ROOT / "session_data.sqlite"))
        if history.error:
            content = history.error
        else:
            emotion_lines = "\n".join(history.emotion_counts or ("No emotion data yet.",))
            recent_lines = "\n".join(history.recent_records or ("No saved records yet.",))
            content = (
                f"Total records: {history.total_records}\n"
                f"Last capture: {history.last_capture}\n\n"
                f"Top emotions:\n{emotion_lines}\n\n"
                f"Recent saved records:\n{recent_lines}"
            )
        self.history_text.configure(state="normal")
        self.history_text.delete("1.0", tk.END)
        self.history_text.insert("1.0", content)
        self.history_text.configure(state="disabled")

    def _on_close(self) -> None:
        self.runtime.stop()
        self._persist_current_settings()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    NeuroGazeApp().run()


if __name__ == "__main__":
    main()
