import { Box, Copy, Download, ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn } from "@/lib/utils";
import type { Tensor } from "@shared/schema";

interface TensorInspectorProps {
  tensors: Tensor[];
  onCopyTensor?: (tensor: Tensor) => void;
  onExportTensor?: (tensor: Tensor) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes}B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)}KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)}GB`;
}

function formatShape(shape: (number | string)[]): string {
  return `[${shape.join(", ")}]`;
}

function getDtypeColor(dtype: string): string {
  if (dtype.startsWith("f")) return "text-chart-1";
  if (dtype.startsWith("i")) return "text-chart-2";
  if (dtype.startsWith("u")) return "text-chart-3";
  if (dtype === "bf16") return "text-chart-4";
  return "text-foreground";
}

interface TensorRowProps {
  tensor: Tensor;
  isExpanded: boolean;
  onToggle: () => void;
  onCopy?: () => void;
  onExport?: () => void;
}

function TensorRow({ tensor, isExpanded, onToggle, onCopy, onExport }: TensorRowProps) {
  const ChevronIcon = isExpanded ? ChevronDown : ChevronRight;

  return (
    <div className={cn(
      "border-b border-border last:border-b-0",
      isExpanded && "bg-accent/30"
    )}>
      <div
        className="flex items-center gap-2 px-3 py-2 cursor-pointer hover-elevate"
        onClick={onToggle}
        data-testid={`tensor-row-${tensor.id}`}
      >
        <ChevronIcon className="h-3 w-3 text-muted-foreground flex-shrink-0" />
        <Box className="h-4 w-4 text-chart-1 flex-shrink-0" />
        <span className="font-mono text-sm truncate flex-1">{tensor.name}</span>
        <span className={cn("font-mono text-xs", getDtypeColor(tensor.dtype))}>
          {tensor.dtype}
        </span>
      </div>
      
      {isExpanded && (
        <div className="px-3 pb-3 pt-1 ml-9 space-y-2">
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
            <div className="text-muted-foreground">Shape</div>
            <div className="font-mono">{formatShape(tensor.shape)}</div>
            
            <div className="text-muted-foreground">Device</div>
            <div className="font-mono text-chart-5">@{tensor.device}</div>
            
            {tensor.memoryBytes && (
              <>
                <div className="text-muted-foreground">Memory</div>
                <div className="font-mono">{formatBytes(tensor.memoryBytes)}</div>
              </>
            )}
          </div>
          
          <div className="flex items-center gap-2 pt-1">
            <Button
              size="sm"
              variant="outline"
              onClick={(e) => {
                e.stopPropagation();
                onCopy?.();
              }}
              data-testid={`button-copy-tensor-${tensor.id}`}
            >
              <Copy className="h-3 w-3 mr-1" />
              Copy
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={(e) => {
                e.stopPropagation();
                onExport?.();
              }}
              data-testid={`button-export-tensor-${tensor.id}`}
            >
              <Download className="h-3 w-3 mr-1" />
              Export
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}

export function TensorInspector({ tensors, onCopyTensor, onExportTensor }: TensorInspectorProps) {
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());

  const toggleExpanded = (id: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  return (
    <div className="flex flex-col h-full" data-testid="tensor-inspector">
      <div className="flex items-center justify-between px-3 py-2 border-b">
        <h3 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
          Tensors
        </h3>
        <span className="text-xs text-muted-foreground">{tensors.length} items</span>
      </div>
      
      <ScrollArea className="flex-1">
        {tensors.length === 0 ? (
          <div className="flex flex-col items-center justify-center gap-2 p-6 text-center">
            <Box className="h-8 w-8 text-muted-foreground" />
            <span className="text-sm text-muted-foreground">No tensors defined</span>
          </div>
        ) : (
          <div>
            {tensors.map((tensor) => (
              <TensorRow
                key={tensor.id}
                tensor={tensor}
                isExpanded={expandedIds.has(tensor.id)}
                onToggle={() => toggleExpanded(tensor.id)}
                onCopy={() => onCopyTensor?.(tensor)}
                onExport={() => onExportTensor?.(tensor)}
              />
            ))}
          </div>
        )}
      </ScrollArea>
    </div>
  );
}
