import { Cpu, MonitorSmartphone, Activity, AlertCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Device, DeviceKind } from "@shared/schema";

interface DeviceMonitorProps {
  devices: Device[];
  activeDeviceId?: string;
  onDeviceSelect: (deviceId: string) => void;
}

function getDeviceIcon(kind: DeviceKind) {
  switch (kind) {
    case "cpu":
      return Cpu;
    case "cuda":
    case "metal":
    case "vulkan":
      return MonitorSmartphone;
    default:
      return Cpu;
  }
}

function getStatusColor(status: Device["status"]): string {
  switch (status) {
    case "active":
      return "bg-status-online";
    case "idle":
      return "bg-status-away";
    case "error":
      return "bg-status-busy";
    default:
      return "bg-status-offline";
  }
}

function Sparkline({ data }: { data: number[] }) {
  const max = Math.max(...data, 1);
  const height = 20;
  const width = 60;
  const points = data.map((v, i) => {
    const x = (i / (data.length - 1)) * width;
    const y = height - (v / max) * height;
    return `${x},${y}`;
  }).join(" ");

  return (
    <svg width={width} height={height} className="text-chart-1">
      <polyline
        points={points}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

interface DeviceCardProps {
  device: Device;
  isActive: boolean;
  onSelect: () => void;
  sparklineData: number[];
}

function DeviceCard({ device, isActive, onSelect, sparklineData }: DeviceCardProps) {
  const Icon = getDeviceIcon(device.kind);

  return (
    <div
      className={cn(
        "flex items-center gap-3 p-3 rounded-lg cursor-pointer border transition-colors",
        isActive 
          ? "bg-accent border-accent-border" 
          : "bg-card border-card-border hover:border-border"
      )}
      onClick={onSelect}
      data-testid={`device-card-${device.id}`}
    >
      <div className="relative">
        <Icon className="h-5 w-5 text-muted-foreground" />
        <div className={cn(
          "absolute -bottom-0.5 -right-0.5 w-2 h-2 rounded-full",
          getStatusColor(device.status)
        )} />
      </div>
      
      <div className="flex-1 min-w-0">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-medium truncate">{device.name}</span>
          <span className="text-xs text-muted-foreground">{device.kind}</span>
        </div>
        <div className="flex items-center justify-between gap-2 mt-1">
          <span className="text-xs text-muted-foreground">
            {device.utilization.toFixed(0)}% usage
          </span>
          {device.memoryGB && (
            <span className="text-xs text-muted-foreground">
              {device.memoryGB}GB
            </span>
          )}
        </div>
      </div>
      
      <div className="flex-shrink-0">
        <Sparkline data={sparklineData} />
      </div>
    </div>
  );
}

export function DeviceMonitor({ devices, activeDeviceId, onDeviceSelect }: DeviceMonitorProps) {
  const generateSparklineData = (deviceId: string) => {
    const seed = deviceId.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
    return Array.from({ length: 10 }, (_, i) => {
      const base = 30 + (seed % 40);
      const variation = Math.sin(i + seed) * 20;
      return Math.max(0, Math.min(100, base + variation));
    });
  };

  return (
    <div className="space-y-2" data-testid="device-monitor">
      <div className="flex items-center justify-between px-1">
        <h3 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
          Devices
        </h3>
        <Activity className="h-3 w-3 text-muted-foreground" />
      </div>
      
      <div className="space-y-2">
        {devices.length === 0 ? (
          <div className="flex items-center justify-center gap-2 p-4 text-sm text-muted-foreground">
            <AlertCircle className="h-4 w-4" />
            <span>No devices configured</span>
          </div>
        ) : (
          devices.map((device) => (
            <DeviceCard
              key={device.id}
              device={device}
              isActive={device.id === activeDeviceId}
              onSelect={() => onDeviceSelect(device.id)}
              sparklineData={generateSparklineData(device.id)}
            />
          ))
        )}
      </div>
    </div>
  );
}
