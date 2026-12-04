let jwtToken = null;
let loggedInUser = null;
let currentSessionId = "";

function applyPreset() {
  const val = document.getElementById("presetAccount").value;
  const [roll, pass] = val.split("|");
  document.getElementById("rollInput").value = roll;
  document.getElementById("passInput").value = pass;
}

async function initWebcamStream() {
  const video = document.getElementById("webcamVideo");
  if (video.srcObject) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    video.srcObject = stream;
  } catch (err) {
    document.getElementById("apiOutputConsole").innerText =
      "Webcam access denied or unavailable: " + err.message;
  }
}

function grabJpegBase64() {
  const video = document.getElementById("webcamVideo");
  const canvas = document.getElementById("captureCanvas");
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, 640, 480);
  return canvas.toDataURL("image/jpeg", 0.85);
}

async function authenticateUser() {
  const rollNumber = document.getElementById("rollInput").value.trim();
  const password = document.getElementById("passInput").value;
  const banner = document.getElementById("authBanner");

  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ roll_number: rollNumber, password })
  });
  const data = await res.json();

  if (!res.ok) {
    banner.style.borderLeftColor = "#b91c1c";
    banner.innerText = "Authentication Failed: " + data.message;
    return;
  }

  jwtToken = data.token;
  loggedInUser = data.user;
  banner.style.borderLeftColor = "#15803d";
  banner.innerText = `Authenticated: ${loggedInUser.full_name} | Role: ${loggedInUser.role.toUpperCase()} | Enrolled: ${loggedInUser.is_enrolled}`;

  if (loggedInUser.role === "instructor") {
    document.getElementById("instructorSection").classList.remove("hidden");
    document.getElementById("studentSection").classList.add("hidden");
  } else {
    document.getElementById("studentSection").classList.remove("hidden");
    document.getElementById("instructorSection").classList.add("hidden");
    await initWebcamStream();
  }
  await loadTelemetryLogs();
}

async function startLectureSession() {
  const res = await fetch("/api/sessions/start", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": "Bearer " + jwtToken
    },
    body: JSON.stringify({
      course_code: document.getElementById("courseInput").value,
      classroom_id: document.getElementById("roomInput").value,
      duration_minutes: parseInt(document.getElementById("durationInput").value, 10)
    })
  });
  const data = await res.json();
  if (res.ok) {
    currentSessionId = data.session_id;
    document.getElementById("sessionIdField").value = currentSessionId;
    document.getElementById("sessionMetaBox").innerHTML =
      `<strong>ACTIVE SESSION ID:</strong> <code>${data.session_id}</code> &bull; Course: ${data.course_code} &bull; Ends: ${data.end_time}`;
  }
}

async function closeLectureSession() {
  if (!currentSessionId) return;
  const res = await fetch("/api/sessions/close", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": "Bearer " + jwtToken
    },
    body: JSON.stringify({ session_id: currentSessionId })
  });
  const data = await res.json();
  document.getElementById("sessionMetaBox").innerHTML =
    `<strong>SESSION CLOSED:</strong> <code>${data.session_id}</code> &bull; Total Present: ${data.total_present_count}`;
}

async function refreshRoster() {
  if (!currentSessionId) return;
  const res = await fetch(`/api/sessions/${currentSessionId}/roster`, {
    headers: { "Authorization": "Bearer " + jwtToken }
  });
  const data = await res.json();
  const tbody = document.getElementById("rosterTableBody");
  if (!data.roster || data.roster.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;">No attendance recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = data.roster.map(r => `
    <tr>
      <td>${r.roll_number}</td>
      <td>${r.full_name}</td>
      <td>${r.euclidean_distance}</td>
      <td>${r.threshold_applied}</td>
      <td>${r.total_latency_ms} ms</td>
      <td>${r.marked_at}</td>
    </tr>
  `).join("");
}

async function runFiveFrameEnrolment() {
  const consoleEl = document.getElementById("apiOutputConsole");
  consoleEl.innerText = "Capturing 5 frontal frames at 400 ms intervals...";
  const frames = [];
  for (let i = 0; i < 5; i++) {
    frames.push(grabJpegBase64());
    await new Promise(resolve => setTimeout(resolve, 400));
  }

  consoleEl.innerText = "Running 3-stage quality gate & InceptionResnetV1 centroid aggregation...";
  const res = await fetch("/api/enrol", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": "Bearer " + jwtToken
    },
    body: JSON.stringify({ user_id: loggedInUser.user_id, frames })
  });
  const data = await res.json();
  consoleEl.innerText = JSON.stringify(data, null, 2);
  await loadTelemetryLogs();
}

async function runLiveVerification() {
  const consoleEl = document.getElementById("apiOutputConsole");
  const sessionId = document.getElementById("sessionIdField").value.trim();
  const tcTag = document.getElementById("testCaseTag").value;
  const subjectType = loggedInUser.cohort_group === "GROUP_B_UNKNOWN" ? "unregistered_stranger" : "genuine_enrolled";

  consoleEl.innerText = "Capturing live probe & executing 1:1 FaceNet verification...";
  const frame = grabJpegBase64();

  const res = await fetch("/api/attendance/verify", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": "Bearer " + jwtToken
    },
    body: JSON.stringify({
      session_id: sessionId,
      frame,
      test_case_id: tcTag,
      subject_type: subjectType
    })
  });
  const data = await res.json();
  consoleEl.innerText = JSON.stringify(data, null, 2);
  await loadTelemetryLogs();
}

async function loadTelemetryLogs() {
  const res = await fetch("/api/admin/telemetry");
  const data = await res.json();
  const tbody = document.getElementById("telemetryTableBody");
  if (!data.recent_logs || data.recent_logs.length === 0) return;
  tbody.innerHTML = data.recent_logs.map(l => `
    <tr>
      <td><strong>${l.test_case_id}</strong></td>
      <td>${l.subject_type}</td>
      <td>${l.outcome_status}</td>
      <td>${l.euclidean_distance !== null ? l.euclidean_distance : "—"}</td>
      <td>${l.threshold_applied}</td>
      <td>${l.total_latency_ms} ms</td>
      <td>${l.logged_at}</td>
    </tr>
  `).join("");
}

window.addEventListener("DOMContentLoaded", loadTelemetryLogs);