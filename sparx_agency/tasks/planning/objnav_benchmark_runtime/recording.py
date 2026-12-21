"""Optional recorder wrappers around the shared runner, never a second run loop.

What a recording is FOR (2026-10-22): a review stands at any action of the
episode and reads what the policy knew and decided there from the log --
``steps.jsonl`` (pose, action, the method's snapshot, the command),
``map_journal.npz`` (the map, the settled unknown and the room partition
of every action, as deltas), ``metrics.json``, ``trajectory.csv`` -- through
``review_recording.py`` (``summary``, ``timeline``, ``step N``, ``map N``,
``events``). The video and the stills are for a person watching; they are
not the record, and nothing in a review should be read off a frame that the
log does not also say.
"""
from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import cv2

from sparx_agency.core.planning.objnav.interfaces.agent import ObjNavAgent
from sparx_agency.core.planning.objnav.interfaces.env import ObjNavEnv
from sparx_agency.tasks.planning.objnav_benchmark.errors import HarnessError
from sparx_agency.tasks.planning.objnav_benchmark.results_io import strict_json, write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.visualization import FRAME_SIZE, method_snapshot, render_dashboard
from sparx_agency.tasks.planning.objnav_benchmark_runtime.floor_panels import FloorPanels
from sparx_agency.tasks.planning.objnav_benchmark_runtime.frontier_cluster_geometry import frontier_cluster_geometry

#: JPEG quality of the optional per-frame stills: high enough to keep the dashboard's small text legible,
#: which the streamed H.264 (CRF default, "veryfast") does not guarantee.
STILL_JPEG_QUALITY = 92


def ffmpeg_executable():
	"""Use installed FFmpeg or imageio's bundled executable, with no download."""
	candidates = [os.environ.get("IMAGEIO_FFMPEG_EXE"), shutil.which("ffmpeg"), str(Path(sys.executable).parent / "ffmpeg")]
	try:
		import imageio_ffmpeg
		candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
	except (ImportError, RuntimeError):
		pass
	for candidate in dict.fromkeys(candidates):
		if not candidate:
			continue
		try:
			result = subprocess.run([candidate, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
			if result.returncode == 0:
				return candidate
		except (OSError, subprocess.TimeoutExpired):
			continue
	raise HarnessError("No working FFmpeg: set IMAGEIO_FFMPEG_EXE to an installed encoder")


class VideoSink:
	"""Streaming browser-playable H.264, with bounded memory."""
	def __init__(self, path, fps, *, size=FRAME_SIZE):
		self.path = Path(path)
		self.temporary = self.path.with_name(self.path.stem + ".partial" + self.path.suffix)
		encoder = ffmpeg_executable()
		self.log = self.path.with_suffix(".encoder.log").open("wb")
		try:
			self.process = subprocess.Popen([
				encoder, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
				"-s", "%dx%d" % size, "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
				"-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.temporary)],
				stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
		except BaseException:
			self.log.close()
			raise

	def write(self, frame):
		try:
			self.process.stdin.write(frame.tobytes())
		except (BrokenPipeError, OSError) as exc:
			raise HarnessError("Video encoder stopped; see its .encoder.log") from exc

	def close(self):
		try:
			self.process.stdin.close()
			if self.process.wait(timeout=60) != 0:
				raise HarnessError("Video encoding failed; see %s" % self.log.name)
			self.temporary.replace(self.path)
		finally:
			if self.process.poll() is None:
				self.process.kill()
				self.process.wait()
			self.log.close()


class PolicyProbe:
	"""Observe the exact command that reaches the converter, including approach paths."""
	def __init__(self, policy):
		self.policy, self.command = policy, None
		self.name = policy.name

	def reset(self, episode, target):
		self.command = None
		return self.policy.reset(episode, target)

	def plan(self, observation):
		self.command = self.policy.plan(observation)
		return self.command

	def notify_blocked(self, observation):
		callback = getattr(self.policy, "notify_blocked", None)
		if callback:
			callback(observation)

	def notify_action(self, observation, action):
		callback = getattr(self.policy, "notify_action", None)
		if callback:
			callback(observation, action)

	def episode_info(self):
		callback = getattr(self.policy, "episode_info", None)
		return callback() if callback is not None else {}


class EpisodeRecorder:
	"""Observed policy state and separate display-only configuration/telemetry.

	``save_frames`` additionally keeps every frame the video receives as a JPEG still under
	``recordings/<key>/frames/<ordinal>_step<step>.jpg`` -- one per decision, plus the terminal
	frame -- so a single moment can be inspected without decoding the video. The FINAL banner
	frame is ``final.jpg``, as before.

	``video=False`` is the log-only recording (2026-11-11, the full MP3D run): ``steps.jsonl``,
	``trajectory.csv``, the map journal, ``metrics.json`` and the live status are written exactly
	as with a video, and no dashboard frame is rendered or encoded -- no ``video.mp4``, no stills,
	no ``final.jpg``, no ``latest.jpg``. The log is the record; a video of any episode can be
	re-made afterwards by replaying it with its recorded LLM answers.
	"""
	def __init__(self, root, policy, fps=6, writer_factory=VideoSink, selected_episode_ids=None, display_floor_counts=None,
	             save_frames=False, video=True, frontier_clusters=False):
		self.root, self.policy = Path(root), policy
		self.fps, self.writer_factory = fps, writer_factory
		self.selected_episode_ids = None if selected_episode_ids is None else set(selected_episode_ids)
		self.display_floor_counts = dict(display_floor_counts or {})
		self.save_frames = bool(save_frames)
		self.render = bool(video)
		self.frontier_clusters = frontier_clusters
		if self.save_frames and not self.render:
			raise ValueError("save_frames keeps the dashboard frames the video receives; a log-only recording renders none")
		self.frames_dir = None
		self.frame_count = 0
		self.panels = None
		self.enabled = True
		self.video = self.trace = self.csv_file = None
		self.episode_dir = None
		self.last_frame = None

	def begin(self, episode, observation, telemetry):
		self.close()
		self.episode_dir = None
		self.frames_dir = None
		self.frame_count = 0
		self.last_frame = None
		self.enabled = self.selected_episode_ids is None or episode.episode_id in self.selected_episode_ids
		if not self.enabled:
			return
		self.episode = episode
		self.started = time.monotonic()
		self.last_snapshot = None
		self._inventory_frame = None
		self.trail = [(observation.pose.x, observation.pose.y)]
		self.floor_trails = {}
		if hasattr(self.policy, "settings"):
			self.panels = FloorPanels(self.display_floor_counts.get(episode.scene_id, 1), self.policy.settings, observation.pose)
		key = hashlib.sha256(episode.episode_id.encode()).hexdigest()[:12]
		self.episode_dir = self.root / "recordings" / key
		self.episode_dir.mkdir(parents=True, exist_ok=True)
		if self.save_frames:
			self.frames_dir = self.episode_dir / "frames"
			self.frames_dir.mkdir(exist_ok=True)
		self.trace = (self.episode_dir / "steps.jsonl").open("w", encoding="utf-8")
		self.csv_file = (self.episode_dir / "trajectory.csv").open("w", newline="", encoding="utf-8")
		self.csv = csv.DictWriter(self.csv_file, fieldnames=(
			"step", "x", "y", "z", "yaw", "camera_pitch", "requested_pitch", "camera_owner", "traversal_state", "connector",
			"distance_to_goal_m", "path_length_m", "wall_s"))
		self.csv.writeheader()
		write_atomically(self.episode_dir / "episode.json", strict_json({
			"episode_id": episode.episode_id, "scene": episode.scene_id, "target": episode.target_category,
			"video_fps": self.fps if self.render else None, "video": self.render,
			"display_floor_count": len(self.panels.slots) if self.panels else None,
			"video_timebase": "one frame per decision; accelerated, not real time" if self.render else None,
			"frames": ("frames/<ordinal>_step<step>.jpg: every video frame as a still; the FINAL banner is final.jpg"
			           if self.save_frames else None),
			"review": ("python -m sparx_agency.tasks.planning.objnav_benchmark_runtime.review_recording <this dir> "
			           "summary | timeline | step N | map N | events -- the log is the record: steps.jsonl holds every "
			           "decision, map_journal.npz the map of every action")}, "recording", indent=2))
		self._position(observation, telemetry)

	def _position(self, observation, telemetry):
		self.display_telemetry = dict(telemetry)
		pose = observation.pose
		snapshot = self.last_snapshot or {}
		camera, transition = snapshot.get("camera", {}), snapshot.get("transition") or {}
		self.csv.writerow(dict(step=int(observation.step), x=pose.x, y=pose.y, z=pose.z, yaw=pose.yaw,
			camera_pitch=pose.camera_pitch, requested_pitch=camera.get("requested_pitch_rad"), camera_owner=camera.get("owner"),
			traversal_state=transition.get("phase", "SEARCH"), connector=transition.get("portal_id"),
			distance_to_goal_m=telemetry.get("distance_to_goal_m"), path_length_m=telemetry.get("path_length_m"),
			wall_s=time.monotonic() - self.started))
		self.csv_file.flush()

	def _geometry_at(self, step):
		"""A stair-spawn survey retains its previous inventory, not the latest map's indices."""
		search = self.policy.frontiers
		inventory_step = search.inventory_step
		paused = getattr(self.policy, '_spawn_paused', False)
		visual = getattr(self.policy, 'visual_floors', None)
		if visual is not None and not search.nodes and inventory_step < step:
			return dict(schema='live-frontier-cells/1', floor_id=self.policy.mapping.floor_id,
			            shape=list(self.panels.shape), origin=list(self.panels.origin),
			            resolution_m=self.panels.resolution, nodes=[], held_from_step=inventory_step,
			            held_reason=visual.state.phase)
		if (paused or visual is not None) and search.nodes and inventory_step < step:
			if self._inventory_frame is None:
				raise ValueError('No recorded frame for held frontier inventory')
			owner, captured, nodes, geometry = self._inventory_frame
			if (owner is not search or captured != inventory_step or nodes.keys() != search.nodes.keys()
					or any(search.nodes[i] is not node for i, node in nodes.items())):
				raise ValueError('Held inventory identity changed without a refresh')
			return dict(geometry, held_from_step=captured, held_reason='spawn_recovery' if paused else visual.state.phase)
		geometry = frontier_cluster_geometry(self.policy)
		self._inventory_frame = (search, inventory_step, dict(search.nodes), geometry)
		return geometry

	def decision(self, observation, decision, command):
		if not self.enabled:
			return
		try:
			snapshot = method_snapshot(self.policy)
			if command is not None:
				snapshot["planned_path"] = [list(p) for p in command.waypoints]
			self.last_snapshot = snapshot
			detail = {"action": decision.action.name, "info": dict(decision.info)}
			row = {"step": int(observation.step), "pose": asdict(observation.pose), "decision": detail, "method": snapshot,
				"command": asdict(command) if command is not None else None}
			if self.frontier_clusters:
				row["frontier_geometry"] = self._geometry_at(int(observation.step))
			if getattr(self, 'action_trace', None) is not None:
				row['audit'] = self.action_trace
			if self.panels is not None:
				self.panels.capture(self.policy, observation)
				row["display_floor_panels"] = self.panels.metadata()
			self.trace.write(strict_json(row, "step recording") + "\n")
			self.trace.flush()
			self._frame(observation, detail, snapshot)
		except HarnessError:
			raise
		except Exception as exc:
			raise HarnessError("Recording failed, not an agent failure: %s" % exc) from exc

	def after_step(self, observation, telemetry, terminal):
		if not self.enabled:
			return
		self.trail.append((observation.pose.x, observation.pose.y))
		self._position(observation, telemetry)
		if terminal:
			self._frame(observation, {}, self.last_snapshot or method_snapshot(self.policy), final=True)

	def _frame(self, observation, decision, snapshot, final=False):
		floor_id = snapshot.get("floor_id", 0)
		trail = self.floor_trails.setdefault(floor_id, [])
		mapping = getattr(self.policy, "mapping", None)
		if not getattr(getattr(mapping, "atlas", None), "in_transition", False):
			point = (observation.pose.x, observation.pose.y)
			if not trail or trail[-1] != point:
				trail.append(point)
		if self.panels is not None:
			self.panels.capture(self.policy, observation)
		closing = snapshot.get("target_closing") or {}
		if self.render:
			self._render(observation, decision, snapshot, closing, trail, final)
		self._live(observation, decision, snapshot, closing)

	def _render(self, observation, decision, snapshot, closing, trail, final):
		"""The dashboard frame of this decision: into the video, the optional still, and ``latest.jpg``."""
		frame = render_dashboard(self.policy, observation, trail, decision, self.episode.episode_id, snapshot,
			final=final, floor_panels=self.panels)
		graph = getattr(self.policy, "graph", None)
		world = getattr(self.policy, "last_world", None)
		room = graph.room_at(world, (observation.pose.x, observation.pose.y)) if graph is not None and world is not None else None
		label = (graph.label_info(room) or {}) if graph is not None and room is not None else {}
		confidence = label.get("confidence")
		confidence_text = "N/A" if confidence is None else "%.2f" % confidence
		goal = getattr(self.policy, "_goal", None)
		kind = getattr(getattr(self.policy, "route_memory", None), "kind", None)
		frontier = ("F%s@%.2f,%.2f" % (snapshot.get("floor_id", 0), goal[0], goal[1])
			if goal is not None and kind == "frontier" else "none")
		text = "Scene: %s | DTG: %s m | Room: %s confidence: %s | Frontier ID: %s" % (
			self.episode.scene_id, self.display_telemetry.get("distance_to_goal_m", "N/A"),
			label.get("label", "unknown"), confidence_text, frontier)
		cv2.rectangle(frame, (0, 839), (1599, 899), (20, 20, 20), -1)
		cv2.putText(frame, text, (12, 866), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
			(230, 230, 230), 1, cv2.LINE_AA)
		xyz = closing.get("xyz")
		range_text = "N/A" if xyz is None else "%.2f m" % math.hypot(xyz[0] - observation.pose.x, xyz[1] - observation.pose.y)
		elapsed = max(time.monotonic() - self.started, 1e-6)
		lock_text = "PERSISTENT LOCK: %s | visible: %s | %s | target range: %s | elapsed: %.1fs | FPS: %.2f" % (
			closing.get("persistent_lock", False), closing.get("visible", False), closing.get("phase", "SEARCH"),
			range_text, elapsed, observation.step / elapsed)
		cv2.putText(frame, lock_text, (12, 891), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
			(80, 230, 255), 1, cv2.LINE_AA)
		if self.video is None:
			self.video = self.writer_factory(self.episode_dir / "video.mp4", self.fps)
		self.video.write(frame)
		if self.frames_dir is not None:
			still = self.frames_dir / ("%05d_step%05d.jpg" % (self.frame_count, int(observation.step)))
			if not cv2.imwrite(str(still), frame, [cv2.IMWRITE_JPEG_QUALITY, STILL_JPEG_QUALITY]):
				raise HarnessError("Cannot write frame still %s" % still)
		self.frame_count += 1
		self.last_frame = frame
		temporary = self.root / "latest.tmp.jpg"
		if not cv2.imwrite(str(temporary), frame):
			raise HarnessError("Cannot write live preview")
		temporary.replace(self.root / "latest.jpg")

	def _live(self, observation, decision, snapshot, closing):
		"""``live.json``: where the episode stands after this decision -- the live page's and the stall watchdog's."""
		search = snapshot.get("search") or {}
		write_atomically(self.root / "live.json", strict_json({
			"episode_id": self.episode.episode_id, "step": int(observation.step), "action": decision.get("action", "terminal"),
			"state": snapshot["state"], "objects": len(snapshot["objects"]), "completed": False,
			"target_closing": closing,
			"room_in_force": search.get("room_in_force"), "next_room": search.get("next_room"),
			"order": search.get("order", []), "elsewhere": search.get("elsewhere"),
			"rooms": [{k: room.get(k) for k in ("id", "label", "prob")} for room in search.get("rooms", ())],
			"openings": [{k: node.get(k) for k in ("id", "label", "prob", "via", "glimpsed", "folded", "targeted")}
			             for node in search.get("openings", ())]},
			"live status"))

	def complete(self, record):
		if self.episode_dir is not None:
			write_atomically(self.episode_dir / "metrics.json", strict_json(record.to_row(), "episode metrics", indent=2))
			if self.last_frame is not None:
				fps = record.steps / record.wall_s if record.wall_s > 0 else 0.0
				text = "FINAL: SR=%d SPL=%.4f DTG=%s m | runtime=%.2fs FPS=%.2f | STOP=%s termination=%s" % (
					record.success, record.spl, record.distance_to_goal_m, record.wall_s, fps, record.stop_called, record.termination)
				cv2.rectangle(self.last_frame, (0, 790), (1599, 838), (20, 20, 20), -1)
				cv2.putText(self.last_frame, text, (12, 819), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
					(80, 230, 255), 1, cv2.LINE_AA)
				if self.video is not None:
					self.video.write(self.last_frame)
				cv2.imwrite(str(self.episode_dir / "final.jpg"), self.last_frame)
		self.close()

	def close(self):
		if self.panels is not None and self.episode_dir is not None:
			self.panels.save(self.episode_dir)
			write_atomically(self.episode_dir / "floor_panels.json", strict_json(self.panels.metadata(), "display floors", indent=2))
			self.panels = None
		video, self.video = self.video, None
		try:
			if video is not None:
				video.close()
		finally:
			for name in ("trace", "csv_file"):
				stream = getattr(self, name)
				if stream is not None:
					stream.close()
					setattr(self, name, None)


class RecordingAgent(ObjNavAgent):
	def __init__(self, agent, probe, recorder):
		self.agent, self.probe, self.recorder = agent, probe, recorder

	@property
	def name(self):
		return self.agent.name

	def reset(self, episode):
		self.agent.reset(episode)

	def act(self, observation):
		if os.environ.get('MP3D_ACTION_TRACE') == '1':
			from .inference_trace import trace_action
			with trace_action(self.recorder.policy) as trace:
				decision = self.agent.act(observation)
			self.recorder.action_trace = trace
		else:
			decision = self.agent.act(observation)
		self.recorder.decision(observation, decision, self.probe.command)
		return decision

	def episode_info(self):
		return self.agent.episode_info()


class RecordingEnv(ObjNavEnv):
	def __init__(self, env, recorder):
		self.env, self.recorder = env, recorder

	@property
	def name(self):
		return self.env.name

	def episode_ids(self):
		return self.env.episode_ids()

	def _telemetry(self):
		# Optional recorder-only hook; never call measure() before episode end.
		hook = getattr(self.env, "evaluation_diagnostics", None)
		return hook() if hook is not None else {}

	def reset(self, episode_id):
		episode, observation = self.env.reset(episode_id)
		self.recorder.begin(episode, observation, self._telemetry())
		return episode, observation

	def step(self, action):
		observation = self.env.step(action)
		self.recorder.after_step(observation, self._telemetry(), self.env.episode_over)
		return observation

	@property
	def episode_over(self):
		return self.env.episode_over

	def pose_confirmed_on_navmesh(self):
		hook = getattr(self.env, "pose_confirmed_on_navmesh", None)
		return bool(hook()) if hook is not None else False

	def placed_pose(self):
		# Checker-only, like the hook above: without it a recorded run's motions are judged by the scalar
		# reproject_m alone, which refuses a turn that carries an off-mesh agent back (LESSONS 2026-11-25).
		hook = getattr(self.env, "placed_pose", None)
		return hook() if hook is not None else None

	def measure(self):
		return self.env.measure()

	def close(self):
		try:
			self.recorder.close()
		finally:
			self.env.close()

