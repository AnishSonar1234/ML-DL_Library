const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const placeholder = document.getElementById("cameraPlaceholder");

const toggleCamBtn = document.getElementById("toggleCamBtn");
const flipCamBtn = document.getElementById("flipCamBtn");
const snapshotBtn = document.getElementById("snapshotBtn");
const captureAddBtn = document.getElementById("captureAddBtn");
const reloadBtn = document.getElementById("reloadBtn");

const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdValue = document.getElementById("thresholdValue");
const detectedBanner = document.getElementById("detectedBanner");
const peopleBadge = document.getElementById("peopleBadge");
const latencyBadge = document.getElementById("latencyBadge");
const peopleList = document.getElementById("peopleList");

const addPersonForm = document.getElementById("addPersonForm");
const personNameInput = document.getElementById("personName");
const personPhotosInput = document.getElementById("personPhotos");
const formMessage = document.getElementById("formMessage");

// Offscreen canvas used to grab mirrored video frames for recognition.
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

let stream = null;
let running = false;
let inFlight = false;
let timerId = null;
let facingMode = "user"; // "user" (front) or "environment" (rear)

function setMessage(text, isError = false) {
  formMessage.textContent = text;
  formMessage.className = "form-message " + (text ? (isError ? "err" : "ok") : "");
}

function renderPeople(people) {
  peopleBadge.textContent = `${people.length} / ${window.APP_CONFIG.maxPeople} people`;
  peopleList.innerHTML = "";

  if (people.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty-roster";
    empty.textContent = "No faces loaded yet. Upload photos or capture from camera below.";
    peopleList.appendChild(empty);
    return;
  }

  for (const person of people) {
    const li = document.createElement("li");
    li.className = "person-item";

    const meta = document.createElement("div");
    meta.className = "person-meta";

    const nameEl = document.createElement("span");
    nameEl.className = "person-name";
    nameEl.textContent = person.name;

    const countEl = document.createElement("span");
    countEl.className = "person-count";
    countEl.textContent = `${person.photos} photo${person.photos === 1 ? "" : "s"}`;

    meta.appendChild(nameEl);
    meta.appendChild(countEl);

    const delBtn = document.createElement("button");
    delBtn.className = "btn btn-danger";
    delBtn.textContent = "Remove";
    delBtn.addEventListener("click", () => deletePerson(person.name));

    li.appendChild(meta);
    li.appendChild(delBtn);
    peopleList.appendChild(li);
  }
}

async function fetchPeople() {
  const res = await fetch("/api/people");
  const data = await res.json();
  renderPeople(data.people || []);
}

async function deletePerson(name) {
  const res = await fetch(`/api/people/${encodeURIComponent(name)}`, {
    method: "DELETE",
  });
  const data = await res.json();
  if (res.ok) {
    renderPeople(data.people || []);
    setMessage(`Removed ${name}.`);
  } else {
    setMessage(data.error || "Could not remove person.", true);
  }
}

function grabFrameBlob(quality = 0.85) {
  return new Promise((resolve) => {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) {
      resolve(null);
      return;
    }
    captureCanvas.width = w;
    captureCanvas.height = h;
    captureCtx.save();
    if (facingMode === "user") {
      captureCtx.translate(w, 0);
      captureCtx.scale(-1, 1);
    }
    captureCtx.drawImage(video, 0, 0, w, h);
    captureCtx.restore();
    captureCanvas.toBlob((blob) => resolve(blob), "image/jpeg", quality);
  });
}

function drawBoxes(faces, frameWidth, frameHeight) {
  const displayW = overlay.clientWidth;
  const displayH = overlay.clientHeight;
  if (overlay.width !== displayW || overlay.height !== displayH) {
    overlay.width = displayW;
    overlay.height = displayH;
  }

  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!faces || faces.length === 0) return;

  // Match object-fit: cover scaling between source frame and visible element.
  const scale = Math.max(displayW / frameWidth, displayH / frameHeight);
  const offsetX = (displayW - frameWidth * scale) / 2;
  const offsetY = (displayH - frameHeight * scale) / 2;

  ctx.font = "600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";

  for (const face of faces) {
    const [bx, by, bw, bh] = face.box;
    const x = bx * scale + offsetX;
    const y = by * scale + offsetY;
    const w = bw * scale;
    const h = bh * scale;

    const color = face.known ? "#2ecc71" : "#e74c3c";
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x, y, w, h);

    const label = face.known ? `${face.name} (${face.confidence}%)` : "Unknown";
    const textWidth = ctx.measureText(label).width;
    const labelH = 24;
    const labelY = Math.max(y - labelH, 0);

    ctx.fillStyle = color;
    ctx.fillRect(x, labelY, textWidth + 14, labelH);

    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, x + 7, labelY + 17);
  }
}

async function recognizeTick() {
  if (!running || inFlight || video.readyState < 2) return;
  inFlight = true;

  try {
    const blob = await grabFrameBlob(0.8);
    if (!blob) return;

    const formData = new FormData();
    formData.append("frame", blob, "frame.jpg");
    formData.append("threshold", thresholdSlider.value);

    const res = await fetch("/api/recognize", { method: "POST", body: formData });
    if (!res.ok) return;
    const data = await res.json();

    drawBoxes(data.faces, data.frame_width, data.frame_height);
    latencyBadge.textContent = `${data.elapsed_ms} ms`;

    const knownNames = [
      ...new Set(data.faces.filter((f) => f.known).map((f) => `${f.name} (${f.confidence}%)`)),
    ];
    if (knownNames.length > 0) {
      detectedBanner.textContent = `Detected: ${knownNames.join(", ")}`;
    } else if (data.faces.length > 0) {
      detectedBanner.textContent = `Detected ${data.faces.length} unknown face(s).`;
    } else {
      detectedBanner.textContent = "No face in frame.";
    }
  } catch (err) {
    console.error(err);
  } finally {
    inFlight = false;
  }
}

async function openCameraStream() {
  const baseConstraints = { width: { ideal: 960 }, height: { ideal: 720 } };
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { ...baseConstraints, facingMode: { exact: facingMode } },
      audio: false,
    });
  } catch {
    return await navigator.mediaDevices.getUserMedia({
      video: { ...baseConstraints, facingMode: { ideal: facingMode } },
      audio: false,
    });
  }
}

function syncMirrorClass() {
  video.classList.toggle("mirrored", facingMode === "user");
  flipCamBtn.textContent = facingMode === "user" ? "Flip: Front" : "Flip: Rear";
}

async function startCamera() {
  try {
    syncMirrorClass();
    stream = await openCameraStream();
    video.srcObject = stream;
    running = true;
    placeholder.style.display = "none";
    toggleCamBtn.textContent = "Stop Camera";
    snapshotBtn.disabled = false;
    captureAddBtn.disabled = false;
    detectedBanner.textContent = "Scanning for faces...";
    timerId = setInterval(recognizeTick, 160);
  } catch (err) {
    detectedBanner.textContent = `Camera error: ${err.message}`;
  }
}

function stopCamera() {
  running = false;
  if (timerId) {
    clearInterval(timerId);
    timerId = null;
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  placeholder.style.display = "flex";
  toggleCamBtn.textContent = "Start Camera";
  snapshotBtn.disabled = true;
  captureAddBtn.disabled = true;
  latencyBadge.textContent = "Idle";
  detectedBanner.textContent = "Camera stopped.";
}

toggleCamBtn.addEventListener("click", () => {
  if (running) stopCamera();
  else startCamera();
});

flipCamBtn.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  syncMirrorClass();
  if (running) {
    stopCamera();
    await startCamera();
  }
});

thresholdSlider.addEventListener("input", () => {
  thresholdValue.textContent = Number(thresholdSlider.value).toFixed(2);
});

snapshotBtn.addEventListener("click", () => {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (!w || !h) return;

  const snap = document.createElement("canvas");
  snap.width = w;
  snap.height = h;
  const sCtx = snap.getContext("2d");

  sCtx.save();
  if (facingMode === "user") {
    sCtx.translate(w, 0);
    sCtx.scale(-1, 1);
  }
  sCtx.drawImage(video, 0, 0, w, h);
  sCtx.restore();
  sCtx.drawImage(overlay, 0, 0, w, h);

  const link = document.createElement("a");
  link.download = `face-snapshot-${Date.now()}.png`;
  link.href = snap.toDataURL("image/png");
  link.click();
});

reloadBtn.addEventListener("click", async () => {
  const res = await fetch("/api/reload", { method: "POST" });
  const data = await res.json();
  renderPeople(data.people || []);
  setMessage("Reloaded faces/ folder.");
});

addPersonForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = personNameInput.value.trim();
  const files = personPhotosInput.files;
  if (!name || !files || files.length === 0) {
    setMessage("Enter a name and choose at least one photo.", true);
    return;
  }

  const formData = new FormData();
  formData.append("name", name);
  for (const file of files) {
    formData.append("photos", file);
  }

  setMessage("Processing photos...");
  const res = await fetch("/api/people", { method: "POST", body: formData });
  const data = await res.json();
  if (res.ok) {
    renderPeople(data.people || []);
    personNameInput.value = "";
    personPhotosInput.value = "";
    setMessage(`Added ${name} (${data.saved} photo(s)).`);
  } else {
    if (data.people) renderPeople(data.people);
    setMessage(data.error || "Upload failed.", true);
  }
});

captureAddBtn.addEventListener("click", async () => {
  const name = personNameInput.value.trim();
  if (!name) {
    setMessage("Enter a person's name first before capturing.", true);
    return;
  }
  const blob = await grabFrameBlob(0.92);
  if (!blob) {
    setMessage("Camera frame not ready yet.", true);
    return;
  }

  const formData = new FormData();
  formData.append("name", name);
  formData.append("photos", blob, `${name}_cam.jpg`);

  setMessage("Capturing & registering face...");
  const res = await fetch("/api/people", { method: "POST", body: formData });
  const data = await res.json();
  if (res.ok) {
    renderPeople(data.people || []);
    personNameInput.value = "";
    setMessage(`Captured and added ${name}!`);
  } else {
    if (data.people) renderPeople(data.people);
    setMessage(data.error || "Could not register face.", true);
  }
});

syncMirrorClass();
fetchPeople();
