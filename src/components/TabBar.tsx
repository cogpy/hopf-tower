import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { VnpuFile, FileType } from "@shared/schema";

interface TabBarProps {
  openFiles: VnpuFile[];
  activeFileId?: string;
  onTabSelect: (fileId: string) => void;
  onTabClose: (fileId: string) => void;
}

function getFileTypeColor(type: FileType): string {
  switch (type) {
    case "emo":
      return "border-chart-1";
    case "eld":
      return "border-chart-2";
    case "elb":
      return "border-chart-3";
    case "emb":
      return "border-chart-4";
    default:
      return "border-transparent";
  }
}

export function TabBar({ openFiles, activeFileId, onTabSelect, onTabClose }: TabBarProps) {
  if (openFiles.length === 0) {
    return null;
  }

  return (
    <div className="flex items-center border-b bg-card overflow-x-auto" data-testid="tab-bar">
      {openFiles.map((file) => {
        const isActive = file.id === activeFileId;
        
        return (
          <div
            key={file.id}
            className={cn(
              "flex items-center gap-2 px-3 py-2 border-b-2 cursor-pointer group min-w-0 max-w-[180px]",
              isActive
                ? cn("bg-background", getFileTypeColor(file.type))
                : "border-transparent hover:bg-accent/50"
            )}
            onClick={() => onTabSelect(file.id)}
            data-testid={`tab-${file.id}`}
          >
            <span className={cn(
              "text-sm font-mono truncate",
              isActive ? "text-foreground" : "text-muted-foreground"
            )}>
              {file.name}
            </span>
            <button
              className={cn(
                "p-0.5 rounded hover:bg-accent",
                isActive ? "opacity-100" : "opacity-0 group-hover:opacity-100"
              )}
              onClick={(e) => {
                e.stopPropagation();
                onTabClose(file.id);
              }}
              data-testid={`button-close-tab-${file.id}`}
            >
              <X className="h-3 w-3 text-muted-foreground" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
