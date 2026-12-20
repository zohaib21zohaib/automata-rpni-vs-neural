/** Export the actual chart/diagram SVG inside a container (never toolbar icons) to SVG or 2x PNG. */

function findTargetSvg(container: HTMLElement): SVGSVGElement | null {
  const marked = container.querySelector<SVGSVGElement>(
    'svg[data-export-target="true"], svg.recharts-surface'
  );
  if (marked) return marked;

  const svgs = Array.from(container.querySelectorAll<SVGSVGElement>("svg"));
  let best: SVGSVGElement | null = null;
  let bestArea = 0;
  for (const svg of svgs) {
    if (svg.classList.contains("lucide")) continue;
    const rect = svg.getBoundingClientRect();
    const area = rect.width * rect.height;
    if (rect.width > 100 && rect.height > 100 && area > bestArea) {
      bestArea = area;
      best = svg;
    }
  }
  return best;
}

function buildExportSvgClone(
  svg: SVGSVGElement,
  width: number,
  height: number,
  darkBg: boolean
): SVGSVGElement {
  const cloned = svg.cloneNode(true) as SVGSVGElement;
  cloned.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  cloned.setAttribute("width", String(width));
  cloned.setAttribute("height", String(height));
  if (!cloned.getAttribute("viewBox")) {
    cloned.setAttribute("viewBox", `0 0 ${width} ${height}`);
  }

  const bgRect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  bgRect.setAttribute("x", "0");
  bgRect.setAttribute("y", "0");
  bgRect.setAttribute("width", "100%");
  bgRect.setAttribute("height", "100%");
  bgRect.setAttribute("fill", darkBg ? "#0f172a" : "#ffffff");
  cloned.insertBefore(bgRect, cloned.firstChild);
  return cloned;
}

export function exportContainerSvg(
  container: HTMLElement | null,
  filename: string,
  darkBg = true
): boolean {
  if (!container) return false;
  const svg = findTargetSvg(container);
  if (!svg) return false;

  const bbox = svg.getBoundingClientRect();
  const width = Math.max(400, Math.round(bbox.width || 800));
  const height = Math.max(300, Math.round(bbox.height || 500));
  const cloned = buildExportSvgClone(svg, width, height, darkBg);

  const serializer = new XMLSerializer();
  const source = serializer.serializeToString(cloned);
  const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename.endsWith(".svg") ? filename : `${filename}.svg`;
  a.click();
  URL.revokeObjectURL(url);
  return true;
}

export function exportContainerPng(
  container: HTMLElement | null,
  filename: string,
  darkBg = true
): boolean {
  if (!container) return false;
  const svg = findTargetSvg(container);
  if (!svg) return false;

  const bbox = svg.getBoundingClientRect();
  const width = Math.max(400, Math.round(bbox.width || 800));
  const height = Math.max(300, Math.round(bbox.height || 500));
  const cloned = buildExportSvgClone(svg, width, height, darkBg);

  const serializer = new XMLSerializer();
  const source = serializer.serializeToString(cloned);
  const svgBlob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);

  const img = new Image();
  img.onload = () => {
    const scale = 2;
    const canvas = document.createElement("canvas");
    canvas.width = width * scale;
    canvas.height = height * scale;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = darkBg ? "#0f172a" : "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, width, height);
      canvas.toBlob((pngBlob) => {
        if (!pngBlob) return;
        const pngUrl = URL.createObjectURL(pngBlob);
        const a = document.createElement("a");
        a.href = pngUrl;
        a.download = filename.endsWith(".png") ? filename : `${filename}.png`;
        a.click();
        URL.revokeObjectURL(pngUrl);
      }, "image/png");
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
  return true;
}
