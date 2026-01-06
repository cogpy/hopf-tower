import { useEffect, useRef, useState } from "react";
import { ZoomIn, ZoomOut, Maximize2, Move } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { Graph, Kernel } from "@shared/schema";

interface GraphVisualizerProps {
  graph: Graph | null;
  kernels: Kernel[];
}

interface NodePosition {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function GraphVisualizer({ graph, kernels }: GraphVisualizerProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [scale, setScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [panStart, setPanStart] = useState({ x: 0, y: 0 });

  const kernelMap = new Map(kernels.map((k) => [k.id, k]));

  const nodePositions: Map<string, NodePosition> = new Map();
  
  if (graph) {
    graph.nodes.forEach((node) => {
      nodePositions.set(node.id, {
        x: node.x,
        y: node.y,
        width: 140,
        height: 50,
      });
    });
  }

  const handleZoomIn = () => setScale((s) => Math.min(s * 1.2, 3));
  const handleZoomOut = () => setScale((s) => Math.max(s / 1.2, 0.3));
  const handleReset = () => {
    setScale(1);
    setPan({ x: 0, y: 0 });
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button === 0) {
      setIsPanning(true);
      setPanStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (isPanning) {
      setPan({
        x: e.clientX - panStart.x,
        y: e.clientY - panStart.y,
      });
    }
  };

  const handleMouseUp = () => {
    setIsPanning(false);
  };

  useEffect(() => {
    const handleWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 0.9 : 1.1;
        setScale((s) => Math.max(0.3, Math.min(3, s * delta)));
      }
    };

    const svg = svgRef.current;
    if (svg) {
      svg.addEventListener("wheel", handleWheel, { passive: false });
      return () => svg.removeEventListener("wheel", handleWheel);
    }
  }, []);

  if (!graph) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-muted-foreground gap-2" data-testid="graph-visualizer-empty">
        <Move className="h-8 w-8" />
        <span className="text-sm">No graph selected</span>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full" data-testid="graph-visualizer">
      <div className="flex items-center justify-between px-3 py-2 border-b">
        <div className="flex items-center gap-2">
          <h3 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
            Graph
          </h3>
          <span className="text-xs font-mono text-foreground">{graph.name}</span>
        </div>
        <div className="flex items-center gap-1">
          <Button
            size="icon"
            variant="ghost"
            onClick={handleZoomOut}
            data-testid="button-zoom-out"
          >
            <ZoomOut className="h-4 w-4" />
          </Button>
          <span className="text-xs text-muted-foreground w-12 text-center">
            {Math.round(scale * 100)}%
          </span>
          <Button
            size="icon"
            variant="ghost"
            onClick={handleZoomIn}
            data-testid="button-zoom-in"
          >
            <ZoomIn className="h-4 w-4" />
          </Button>
          <Button
            size="icon"
            variant="ghost"
            onClick={handleReset}
            data-testid="button-zoom-reset"
          >
            <Maximize2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
      
      <div className="flex-1 overflow-hidden bg-muted/20">
        <svg
          ref={svgRef}
          className="w-full h-full cursor-grab active:cursor-grabbing"
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
        >
          <defs>
            <marker
              id="arrowhead"
              markerWidth="10"
              markerHeight="7"
              refX="9"
              refY="3.5"
              orient="auto"
            >
              <polygon
                points="0 0, 10 3.5, 0 7"
                className="fill-muted-foreground"
              />
            </marker>
          </defs>
          
          <g transform={`translate(${pan.x}, ${pan.y}) scale(${scale})`}>
            {graph.edges.map((edge) => {
              const fromPos = nodePositions.get(edge.from);
              const toPos = nodePositions.get(edge.to);
              if (!fromPos || !toPos) return null;
              
              const fromX = fromPos.x + fromPos.width / 2;
              const fromY = fromPos.y + fromPos.height;
              const toX = toPos.x + toPos.width / 2;
              const toY = toPos.y;
              
              return (
                <line
                  key={edge.id}
                  x1={fromX}
                  y1={fromY}
                  x2={toX}
                  y2={toY - 5}
                  className="stroke-muted-foreground"
                  strokeWidth="1.5"
                  markerEnd="url(#arrowhead)"
                />
              );
            })}
            
            {graph.nodes.map((node) => {
              const kernel = kernelMap.get(node.kernelId);
              const pos = nodePositions.get(node.id);
              if (!pos) return null;
              
              return (
                <g key={node.id} transform={`translate(${pos.x}, ${pos.y})`}>
                  <rect
                    width={pos.width}
                    height={pos.height}
                    rx="6"
                    className="fill-card stroke-border"
                    strokeWidth="1"
                  />
                  <text
                    x={pos.width / 2}
                    y={pos.height / 2}
                    textAnchor="middle"
                    dominantBaseline="central"
                    className="fill-foreground text-xs font-mono"
                  >
                    {kernel?.name || node.kernelId}
                  </text>
                </g>
              );
            })}
          </g>
        </svg>
      </div>
    </div>
  );
}
