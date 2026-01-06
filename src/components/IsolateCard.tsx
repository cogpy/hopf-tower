import { Play, Pause, AlertCircle, Cpu, MemoryStick } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardHeader, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { Isolate, MembraneType } from "@shared/schema";

interface IsolateCardProps {
  isolate: Isolate;
  onClick?: () => void;
}

function getMembraneColor(membrane: MembraneType): string {
  switch (membrane) {
    case "inner":
      return "bg-chart-1/20 text-chart-1 border-chart-1/30";
    case "trans":
      return "bg-chart-2/20 text-chart-2 border-chart-2/30";
    case "outer":
      return "bg-chart-3/20 text-chart-3 border-chart-3/30";
    default:
      return "";
  }
}

function getStatusIcon(status: Isolate["status"]) {
  switch (status) {
    case "running":
      return Play;
    case "idle":
      return Pause;
    case "error":
      return AlertCircle;
    default:
      return Pause;
  }
}

function getStatusColor(status: Isolate["status"]): string {
  switch (status) {
    case "running":
      return "text-status-online";
    case "idle":
      return "text-status-away";
    case "error":
      return "text-status-busy";
    default:
      return "text-muted-foreground";
  }
}

export function IsolateCard({ isolate, onClick }: IsolateCardProps) {
  const StatusIcon = getStatusIcon(isolate.status);

  return (
    <Card
      className="cursor-pointer hover-elevate transition-colors"
      onClick={onClick}
      data-testid={`isolate-card-${isolate.id}`}
    >
      <CardHeader className="flex flex-row items-center justify-between gap-4 pb-2">
        <div className="flex items-center gap-2 min-w-0">
          <StatusIcon className={cn("h-4 w-4 flex-shrink-0", getStatusColor(isolate.status))} />
          <span className="font-mono font-medium truncate">{isolate.name}</span>
        </div>
        <Badge
          variant="outline"
          className={cn("text-xs font-mono", getMembraneColor(isolate.membrane))}
        >
          {isolate.membrane}
        </Badge>
      </CardHeader>
      
      <CardContent>
        <div className="flex items-center gap-4 text-xs text-muted-foreground">
          <div className="flex items-center gap-1">
            <Cpu className="h-3 w-3" />
            <span>{isolate.resourceUsage.cpuPercent.toFixed(1)}%</span>
          </div>
          <div className="flex items-center gap-1">
            <MemoryStick className="h-3 w-3" />
            <span>{isolate.resourceUsage.memoryMB.toFixed(0)}MB</span>
          </div>
          <div className="flex items-center gap-1 ml-auto">
            <span>{isolate.ports.length} ports</span>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
