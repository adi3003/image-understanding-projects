// Shared by the pages: start of the page, drawing on a photo, and tables.

// Ask the server for the names of the samples and make a button for each one. Returns everything the server said.
async function startPage(useSample) {
  try {
    const info = await (await callApi("/api/info")).json();
    $("samples").replaceChildren(...info.samples.map((name, i) => {
      const button = document.createElement("button");
      button.className = "quiet";
      button.textContent = `Try sample ${i + 1}`;
      button.addEventListener("click", () => loadSample(name).then(useSample).catch((error) => setStatus(error.message, "error")));
      return button;
    }));
    return info;
  } catch (error) {
    setStatus(error.message, "error");
    return null;
  }
}

// Draw the photo with a frame around each thing. A mark has a box [x1, y1, x2, y2] or corners [[x, y], ...], a color and a text.
async function drawPhoto(canvas, file, data, marks) {
  const photo = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.max(1, 700 / data.width);       // draw small pictures larger, so the text on them can be read
  canvas.width = Math.round(data.width * scale);
  canvas.height = Math.round(data.height * scale);
  const pen = canvas.getContext("2d");
  pen.scale(scale, scale);
  const size = Math.max(14 / scale, data.width / 45);
  pen.drawImage(photo, 0, 0, data.width, data.height);
  pen.font = `600 ${size}px system-ui, sans-serif`;
  for (const { box, corners, color, text, thin } of marks) {
    const points = corners || [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]];
    pen.lineWidth = Math.max(1 / scale, data.width / (thin ? 600 : 250));
    pen.strokeStyle = color;
    pen.beginPath();
    points.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)));
    pen.closePath();
    pen.stroke();
    if (!text) continue;
    const wide = pen.measureText(text).width + size * 0.6;
    const left = Math.max(0, Math.min(Math.min(...points.map(([x]) => x)), data.width - wide));   // keep the text inside the picture
    const top = Math.max(0, Math.min(...points.map(([, y]) => y)) - size * 1.3);
    pen.fillStyle = "rgba(0,0,0,.72)";
    pen.fillRect(left, top, wide, size * 1.3);
    pen.fillStyle = "#fff";
    pen.fillText(text, left + size * 0.3, top + size);
  }
}

// Each row is a list of texts, numbers or elements. Columns in numberColumns are aligned to the right.
function fillTable(id, rows, numberColumns = []) {
  $(id).replaceChildren(...rows.map((values) => {
    const row = document.createElement("tr");
    values.forEach((value, i) => {
      const cell = row.insertCell();
      cell.append(value);                      // append() adds plain text safely, never HTML
      if (numberColumns.includes(i)) cell.className = "num";
    });
    return row;
  }));
}

function makeTag(text, bad = false) {
  const tag = document.createElement("span");
  tag.className = bad ? "tag bad" : "tag";
  tag.textContent = text;
  return tag;
}
