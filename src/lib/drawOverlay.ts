import { CropBox, HAND_CONNECTIONS, HandednessCategory, Landmark3D } from './landmarkFeatures';

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

export function drawHandOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hands: Landmark3D[][],
  handedness: HandednessCategory[][],
  cropBox: CropBox | null,
  srcWidth: number,
  srcHeight: number,
  showSkeleton: boolean,
  showCropBox: boolean,
) {
  ctx.clearRect(0, 0, width, height);

  // Draw MobileNetV2 square hand crop box with corner reticles
  if (showCropBox && cropBox && srcWidth > 0 && srcHeight > 0) {
    const sx = width / srcWidth;
    const sy = height / srcHeight;
    const x = cropBox.x1 * sx;
    const y = cropBox.y1 * sy;
    const w = (cropBox.x2 - cropBox.x1) * sx;
    const h = (cropBox.y2 - cropBox.y1) * sy;

    ctx.save();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.45)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(x, y, w, h);

    // Corner brackets
    const bLen = Math.min(18, w * 0.18, h * 0.18);
    ctx.setLineDash([]);
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.beginPath();
    // Top-left
    ctx.moveTo(x, y + bLen); ctx.lineTo(x, y); ctx.lineTo(x + bLen, y);
    // Top-right
    ctx.moveTo(x + w - bLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + bLen);
    // Bottom-right
    ctx.moveTo(x + w, y + h - bLen); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - bLen, y + h);
    // Bottom-left
    ctx.moveTo(x + bLen, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - bLen);
    ctx.stroke();

    // Small crop label
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(8, 11, 16, 0.78)';
    const tag = 'CROP 224×224';
    const tw = ctx.measureText(tag).width + 10;
    const labelY = y > 20 ? y - 18 : y + 4;
    ctx.fillRect(x, labelY, tw, 15);
    ctx.fillStyle = '#22d3ee';
    ctx.fillText(tag, x + 5, labelY + 11);
    ctx.restore();
  }

  if (!showSkeleton || hands.length === 0) return;

  for (let hIdx = 0; hIdx < hands.length; hIdx++) {
    const lms = hands[hIdx];
    const side = handedness[hIdx]?.[0]?.categoryName ?? '';
    const isRight = side === 'Right';
    const lineColor = isRight ? 'rgba(245, 158, 11, 0.85)' : 'rgba(34, 211, 238, 0.9)';
    const jointColor = isRight ? '#fbbf24' : '#67e8f9';

    // Bones
    ctx.save();
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const pa = lms[a];
      const pb = lms[b];
      ctx.moveTo(pa.x * width, pa.y * height);
      ctx.lineTo(pb.x * width, pb.y * height);
    }
    ctx.stroke();

    // Joints
    for (let i = 0; i < lms.length; i++) {
      const p = lms[i];
      const px = p.x * width;
      const py = p.y * height;
      const isTip = FINGERTIP_INDICES.has(i);
      const r = isTip ? 4.5 : i === 0 ? 4 : 2.8;

      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? '#080b10' : jointColor;
      ctx.fill();
      if (isTip) {
        ctx.strokeStyle = jointColor;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    ctx.restore();
  }
}
