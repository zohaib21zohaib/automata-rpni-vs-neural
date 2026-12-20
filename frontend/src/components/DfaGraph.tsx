import React, { useId, useMemo, useRef, useState } from "react";
import { Download, Image as ImageIcon, LayoutGrid, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { GraphEdge, GraphNode } from "../types";
import { exportContainerPng, exportContainerSvg } from "../utils/exportPlot";

interface DfaGraphProps {
  title?: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  height?: number;
  layout?: "auto" | "circular" | "layered";
  activeState?: number | null;
  highlightPair?: { red?: number | null; blue?: number | null } | null;
  truncated?: boolean;
  totalActiveStates?: number;
  darkMode?: boolean;
}

interface PositionedNode extends GraphNode {
  x: number;
  y: number;
}

export const DfaGraph: React.FC<DfaGraphProps> = ({
  title,
  nodes,
  edges,
  height = 380,
  layout = "auto",
  activeState = null,
  highlightPair = null,
  truncated = false,
  totalActiveStates,
  darkMode = true,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const rawId = useId();
  const uid = rawId.replace(/[^a-zA-Z0-9]/g, "");
  const arrowDefaultId = `arrow-default-${uid}`;
  const arrowStartId = `arrow-start-${uid}`;

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [layoutMode, setLayoutMode] = useState<"auto" | "circular" | "layered">(layout);
  const [draggingPan, setDraggingPan] = useState<{ sx: number; sy: number; px: number; py: number } | null>(null);
  const [hoveredNode, setHoveredNode] = useState<string | null>(null);

  const width = 760;
  const svgHeight = height;

  const resolvedLayout = useMemo(() => {
    if (layoutMode !== "auto") return layoutMode;
    const hasRoles = nodes.some((n) => n.role === "blue" || n.role === "white");
    return hasRoles && nodes.length > 6 ? "layered" : "circular";
  }, [layoutMode, nodes]);

  const cycleLayout = () => {
    setLayoutMode((prev) => (prev === "auto" ? "circular" : prev === "circular" ? "layered" : "auto"));
  };

  const positioned = useMemo<PositionedNode[]>(() => {
    if (nodes.length === 0) return [];

    if (resolvedLayout === "layered") {
      // BFS layering from start node
      const adj = new Map<string, string[]>();
      edges.forEach((e) => {
        if (!adj.has(e.source)) adj.set(e.source, []);
        adj.get(e.source)!.push(e.target);
      });
      const startNode = nodes.find((n) => n.is_start) || nodes[0];
      const depth = new Map<string, number>([[startNode.id, 0]]);
      const q = [startNode.id];
      while (q.length > 0) {
        const u = q.shift()!;
        const d = depth.get(u)!;
        for (const v of adj.get(u) || []) {
          if (!depth.has(v)) {
            depth.set(v, d + 1);
            q.push(v);
          }
        }
      }
      const maxD = Math.max(1, ...Array.from(depth.values()));
      const byLayer = new Map<number, GraphNode[]>();
      nodes.forEach((n) => {
        const d = depth.get(n.id) ?? maxD;
        if (!byLayer.has(d)) byLayer.set(d, []);
        byLayer.get(d)!.push(n);
      });

      const padX = 70;
      const padY = 55;
      const usableW = width - padX * 2;
      const usableH = svgHeight - padY * 2;
      const layerKeys = Array.from(byLayer.keys()).sort((a, b) => a - b);

      const out: PositionedNode[] = [];
      layerKeys.forEach((layerIdx, li) => {
        const group = byLayer.get(layerIdx)!;
        const x = layerKeys.length === 1 ? width / 2 : padX + (li / (layerKeys.length - 1)) * usableW;
        group.forEach((node, idx) => {
          const y =
            group.length === 1
              ? svgHeight / 2
              : padY + ((idx + 0.5) / group.length) * usableH;
          out.push({ ...node, x, y });
        });
      });
      return out;
    }

    // Circular / concentric ring layout (handles up to 50 states cleanly)
    const n = nodes.length;
    const cx = width / 2;
    const cy = svgHeight / 2;
    if (n === 1) {
      return [{ ...nodes[0], x: cx, y: cy }];
    }
    if (n <= 18) {
      const rx = Math.min(265, width * 0.36);
      const ry = Math.min(148, svgHeight * 0.36);
      return nodes.map((node, i) => {
        const angle = (2 * Math.PI * i) / n - Math.PI / 2;
        return {
          ...node,
          x: cx + rx * Math.cos(angle),
          y: cy + ry * Math.sin(angle),
        };
      });
    }
    // Two concentric rings for 19-50 states
    const innerCount = Math.floor(n * 0.38);
    const outerCount = n - innerCount;
    return nodes.map((node, i) => {
      if (i < innerCount) {
        const angle = (2 * Math.PI * i) / innerCount - Math.PI / 2;
        return {
          ...node,
          x: cx + 135 * Math.cos(angle),
          y: cy + 82 * Math.sin(angle),
        };
      }
      const j = i - innerCount;
      const angle = (2 * Math.PI * j) / outerCount - Math.PI / 2;
      return {
        ...node,
        x: cx + 285 * Math.cos(angle),
        y: cy + 155 * Math.sin(angle),
      };
    });
  }, [nodes, edges, resolvedLayout, svgHeight]);

  const posMap = useMemo(() => {
    const m = new Map<string, PositionedNode>();
    positioned.forEach((n) => m.set(n.id, n));
    return m;
  }, [positioned]);

  const edgeSet = useMemo(() => {
    const s = new Set<string>();
    edges.forEach((e) => s.add(`${e.source}->${e.target}`));
    return s;
  }, [edges]);

  const nodeRadius = nodes.length > 28 ? 13 : nodes.length > 14 ? 16 : 20;
  const strokeMain = darkMode ? "#94a3b8" : "#475569";
  const labelBg = darkMode ? "#0f172a" : "#ffffff";

  return (
    <div
      ref={containerRef}
      className={`rounded-xl border ${
        darkMode ? "border-slate-800 bg-slate-900/70" : "border-slate-200 bg-white"
      } overflow-hidden shadow-sm`}
    >
      <div
        className={`flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b ${
          darkMode ? "border-slate-800 bg-slate-900" : "border-slate-200 bg-slate-50"
        }`}
      >
        <div className="flex items-center gap-2.5">
          {title && <span className="text-sm font-semibold tracking-tight">{title}</span>}
          <span
            className={`text-xs px-2 py-0.5 rounded-full font-mono ${
              darkMode ? "bg-slate-800 text-slate-300" : "bg-slate-200 text-slate-700"
            }`}
          >
            {totalActiveStates ?? nodes.length} states · {edges.length} edges
          </span>
          {truncated && (
            <span className="text-[11px] px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-400 border border-amber-500/30">
              Showing frontier ({nodes.length}/{totalActiveStates})
            </span>
          )}
        </div>
        <div className="flex items-center gap-1" onMouseDown={(e) => e.stopPropagation()}>
          <button
            type="button"
            onClick={cycleLayout}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md hover:bg-slate-800/60 text-[11px] font-mono text-slate-400 hover:text-slate-200"
            title="Cycle layout (auto / circular / layered)"
          >
            <LayoutGrid className="w-3.5 h-3.5" />
            {layoutMode}
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.4, +(z + 0.2).toFixed(2)))}
            className="p-1.5 rounded-md hover:bg-slate-800/60 text-slate-400 hover:text-slate-200"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.2).toFixed(2)))}
            className="p-1.5 rounded-md hover:bg-slate-800/60 text-slate-400 hover:text-slate-200"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            className="p-1.5 rounded-md hover:bg-slate-800/60 text-slate-400 hover:text-slate-200"
            title="Reset view"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => exportContainerPng(containerRef.current, title || "dfa-graph", darkMode)}
            className="p-1.5 rounded-md hover:bg-slate-800/60 text-slate-400 hover:text-slate-200"
            title="Export PNG"
          >
            <ImageIcon className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => exportContainerSvg(containerRef.current, title || "dfa-graph", darkMode)}
            className="p-1.5 rounded-md hover:bg-slate-800/60 text-slate-400 hover:text-slate-200"
            title="Export SVG"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div
        className="relative select-none cursor-grab active:cursor-grabbing"
        onMouseDown={(e) =>
          setDraggingPan({ sx: e.clientX, sy: e.clientY, px: pan.x, py: pan.y })
        }
        onMouseMove={(e) => {
          if (!draggingPan) return;
          setPan({
            x: draggingPan.px + (e.clientX - draggingPan.sx),
            y: draggingPan.py + (e.clientY - draggingPan.sy),
          });
        }}
        onMouseUp={() => setDraggingPan(null)}
        onMouseLeave={() => setDraggingPan(null)}
      >
        <svg
          data-export-target="true"
          viewBox={`0 0 ${width} ${svgHeight}`}
          className="w-full block"
          style={{ height: `${svgHeight}px` }}
        >
          <defs>
            <marker
              id={arrowDefaultId}
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3"
              orient="auto"
              markerUnits="strokeWidth"
            >
              <path d="M0,0 L0,6 L7,3 z" fill={strokeMain} />
            </marker>
            <marker
              id={arrowStartId}
              markerWidth="8"
              markerHeight="8"
              refX="7"
              refY="3"
              orient="auto"
              markerUnits="strokeWidth"
            >
              <path d="M0,0 L0,6 L7,3 z" fill="#10b981" />
            </marker>
          </defs>

          <g transform={`translate(${pan.x}, ${pan.y}) translate(${width / 2}, ${svgHeight / 2}) scale(${zoom}) translate(${-width / 2}, ${-svgHeight / 2})`}>
            {/* Edges */}
            {edges.map((edge) => {
              const src = posMap.get(edge.source);
              const dst = posMap.get(edge.target);
              if (!src || !dst) return null;

              const isRelated =
                hoveredNode === null || hoveredNode === edge.source || hoveredNode === edge.target;
              const opacity = hoveredNode ? (isRelated ? 0.95 : 0.16) : 0.65;

              if (edge.source === edge.target) {
                const loopR = nodeRadius + 13;
                const d = `M ${src.x - 6} ${src.y - nodeRadius + 2} C ${src.x - 20} ${
                  src.y - loopR - 18
                }, ${src.x + 20} ${src.y - loopR - 18}, ${src.x + 6} ${src.y - nodeRadius + 2}`;
                return (
                  <g key={edge.id} opacity={opacity}>
                    <path
                      d={d}
                      fill="none"
                      stroke={strokeMain}
                      strokeWidth={1.35}
                      markerEnd={`url(#${arrowDefaultId})`}
                    />
                    <rect
                      x={src.x - 11}
                      y={src.y - nodeRadius - 29}
                      width={22}
                      height={14}
                      rx={3}
                      fill={labelBg}
                      opacity={0.9}
                    />
                    <text
                      x={src.x}
                      y={src.y - nodeRadius - 19}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="monospace"
                      fill={darkMode ? "#cbd5e1" : "#334155"}
                    >
                      {edge.label}
                    </text>
                  </g>
                );
              }

              const dx = dst.x - src.x;
              const dy = dst.y - src.y;
              const dist = Math.hypot(dx, dy) || 1;
              const ux = dx / dist;
              const uy = dy / dist;

              const hasReverse = edgeSet.has(`${edge.target}->${edge.source}`);
              const curveOffset = hasReverse ? 22 : nodes.length > 16 ? 10 : 6;
              const nx = -uy;
              const ny = ux;

              const startX = src.x + ux * (nodeRadius + 2);
              const startY = src.y + uy * (nodeRadius + 2);
              const endX = dst.x - ux * (nodeRadius + 5);
              const endY = dst.y - uy * (nodeRadius + 5);
              const ctrlX = (startX + endX) / 2 + nx * curveOffset;
              const ctrlY = (startY + endY) / 2 + ny * curveOffset;

              const labelX = 0.25 * startX + 0.5 * ctrlX + 0.25 * endX;
              const labelY = 0.25 * startY + 0.5 * ctrlY + 0.25 * endY;

              return (
                <g key={edge.id} opacity={opacity}>
                  <path
                    d={`M ${startX} ${startY} Q ${ctrlX} ${ctrlY} ${endX} ${endY}`}
                    fill="none"
                    stroke={strokeMain}
                    strokeWidth={1.35}
                    markerEnd={`url(#${arrowDefaultId})`}
                  />
                  {nodes.length <= 28 && (
                    <>
                      <rect
                        x={labelX - 10}
                        y={labelY - 8}
                        width={20}
                        height={14}
                        rx={3}
                        fill={labelBg}
                        opacity={0.9}
                      />
                      <text
                        x={labelX}
                        y={labelY + 2}
                        textAnchor="middle"
                        fontSize="10"
                        fontFamily="monospace"
                        fill={darkMode ? "#cbd5e1" : "#334155"}
                      >
                        {edge.label}
                      </text>
                    </>
                  )}
                </g>
              );
            })}

            {/* Start Arrow */}
            {positioned
              .filter((n) => n.is_start)
              .map((start) => (
                <g key="start-arrow">
                  <line
                    x1={start.x - nodeRadius - 26}
                    y1={start.y}
                    x2={start.x - nodeRadius - 4}
                    y2={start.y}
                    stroke="#10b981"
                    strokeWidth={2}
                    markerEnd={`url(#${arrowStartId})`}
                  />
                </g>
              ))}

            {/* Nodes */}
            {positioned.map((node) => {
              const isActive = activeState !== null && node.state === activeState;
              const isHighlightedRed = highlightPair?.red === node.state;
              const isHighlightedBlue = highlightPair?.blue === node.state;

              let fill = darkMode ? "#1e293b" : "#f8fafc";
              let stroke = darkMode ? "#64748b" : "#475569";

              if (node.role === "red") {
                fill = darkMode ? "rgba(244, 63, 94, 0.22)" : "rgba(244, 63, 94, 0.14)";
                stroke = "#f43f5e";
              } else if (node.role === "blue") {
                fill = darkMode ? "rgba(56, 189, 248, 0.22)" : "rgba(14, 165, 233, 0.14)";
                stroke = "#38bdf8";
              } else if (node.is_accept) {
                fill = darkMode ? "rgba(16, 185, 129, 0.18)" : "rgba(16, 185, 129, 0.14)";
                stroke = "#10b981";
              }

              if (isHighlightedRed) {
                stroke = "#fb7185";
                fill = "rgba(244, 63, 94, 0.38)";
              }
              if (isHighlightedBlue) {
                stroke = "#38bdf8";
                fill = "rgba(56, 189, 248, 0.38)";
              }
              if (isActive) {
                stroke = "#f59e0b";
                fill = "rgba(245, 158, 11, 0.35)";
              }

              return (
                <g
                  key={node.id}
                  onMouseEnter={() => setHoveredNode(node.id)}
                  onMouseLeave={() => setHoveredNode(null)}
                  className="cursor-pointer"
                >
                  {(isActive || isHighlightedRed || isHighlightedBlue) && (
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r={nodeRadius + 5}
                      fill="none"
                      stroke={stroke}
                      strokeWidth={2}
                      opacity={0.5}
                    />
                  )}
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={nodeRadius}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={isActive ? 2.5 : 1.8}
                  />
                  {node.is_accept && (
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r={Math.max(4, nodeRadius - 4.5)}
                      fill="none"
                      stroke={stroke}
                      strokeWidth={1.4}
                    />
                  )}
                  {node.role && node.is_reject && !node.is_accept && (
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r={Math.max(4, nodeRadius - 4.5)}
                      fill="none"
                      stroke="#f43f5e"
                      strokeWidth={1.2}
                      strokeDasharray="2.5 2"
                    />
                  )}
                  <text
                    x={node.x}
                    y={node.y + 3.5}
                    textAnchor="middle"
                    fontSize={nodes.length > 26 ? "9" : "11"}
                    fontWeight={600}
                    fontFamily="monospace"
                    fill={darkMode ? "#f1f5f9" : "#0f172a"}
                  >
                    {node.label}
                  </text>
                </g>
              );
            })}
          </g>
        </svg>

        {/* Legend bar */}
        <div
          className={`flex flex-wrap items-center gap-4 px-4 py-2 text-[11px] border-t ${
            darkMode
              ? "border-slate-800/80 bg-slate-950/50 text-slate-400"
              : "border-slate-200 bg-slate-50 text-slate-600"
          }`}
        >
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full border-2 border-emerald-500 inline-block" />
            Accepting (double ring)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-emerald-500 inline-block" /> Start state
          </span>
          {nodes.some((n) => n.role === "red" || n.role === "blue") && (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-500/40 border border-rose-500 inline-block" />
                RED (consolidated)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-sky-500/40 border border-sky-400 inline-block" />
                BLUE (frontier)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full border border-dashed border-rose-400 inline-block" />
                Rejecting (S−, dashed)
              </span>
            </>
          )}
          <span className="ml-auto text-slate-500">Drag canvas to pan · Hover node to isolate edges</span>
        </div>
      </div>
    </div>
  );
};
