import { useState, useMemo, useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { Search, ChevronDown, Settings, Plus, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Skeleton } from "@/components/ui/skeleton";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ThemeToggle } from "@/components/ThemeToggle";
import { FileTree } from "@/components/FileTree";
import { CodeEditor } from "@/components/CodeEditor";
import { DeviceMonitor } from "@/components/DeviceMonitor";
import { TensorInspector } from "@/components/TensorInspector";
import { GraphVisualizer } from "@/components/GraphVisualizer";
import { TabBar } from "@/components/TabBar";
import type { 
  VnpuFile, 
  Device, 
  Tensor, 
  Kernel, 
  Graph,
  MembraneType,
  EditorState 
} from "@shared/schema";

function flattenFiles(files: VnpuFile[]): VnpuFile[] {
  const result: VnpuFile[] = [];
  for (const file of files) {
    if (file.type !== "folder") {
      result.push(file);
    }
    if (file.children) {
      result.push(...flattenFiles(file.children));
    }
  }
  return result;
}

function findFileById(files: VnpuFile[], id: string): VnpuFile | undefined {
  for (const file of files) {
    if (file.id === id) return file;
    if (file.children) {
      const found = findFileById(file.children, id);
      if (found) return found;
    }
  }
  return undefined;
}

function FileSkeleton() {
  return (
    <div className="p-2 space-y-2">
      {[1, 2, 3, 4, 5].map((i) => (
        <Skeleton key={i} className="h-6 w-full" />
      ))}
    </div>
  );
}

function PanelSkeleton() {
  return (
    <div className="p-3 space-y-3">
      {[1, 2, 3].map((i) => (
        <Skeleton key={i} className="h-16 w-full rounded-lg" />
      ))}
    </div>
  );
}

export default function IDEPage() {
  const [localFiles, setLocalFiles] = useState<VnpuFile[]>([]);
  const [openFileIds, setOpenFileIds] = useState<string[]>([]);
  const [activeFileId, setActiveFileId] = useState<string | undefined>();
  const [activeDeviceId, setActiveDeviceId] = useState<string | undefined>();
  const [activeMembrane, setActiveMembrane] = useState<MembraneType>("inner");
  const [rightPanelTab, setRightPanelTab] = useState("tensors");
  const [searchQuery, setSearchQuery] = useState("");

  const [editorState] = useState<EditorState>({
    line: 1,
    column: 1,
    membrane: "inner",
    device: undefined,
  });

  const { data: apiFiles = [], isLoading: filesLoading } = useQuery<VnpuFile[]>({
    queryKey: ["/api/files"],
  });

  const { data: devices = [], isLoading: devicesLoading } = useQuery<Device[]>({
    queryKey: ["/api/devices"],
  });

  const { data: tensors = [], isLoading: tensorsLoading } = useQuery<Tensor[]>({
    queryKey: ["/api/tensors"],
  });

  const { data: kernels = [], isLoading: kernelsLoading } = useQuery<Kernel[]>({
    queryKey: ["/api/kernels"],
  });

  const { data: graphs = [], isLoading: graphsLoading } = useQuery<Graph[]>({
    queryKey: ["/api/graphs"],
  });

  useEffect(() => {
    if (apiFiles.length > 0 && localFiles.length === 0) {
      setLocalFiles(apiFiles);
      const allFlat = flattenFiles(apiFiles);
      if (allFlat.length > 0 && !activeFileId) {
        setActiveFileId(allFlat[0].id);
        setOpenFileIds([allFlat[0].id]);
      }
    }
  }, [apiFiles, localFiles.length, activeFileId]);

  useEffect(() => {
    if (devices.length > 0 && !activeDeviceId) {
      setActiveDeviceId(devices[0].id);
    }
  }, [devices, activeDeviceId]);

  const activeGraph = useMemo(() => {
    return graphs.length > 0 ? graphs[0] : null;
  }, [graphs]);

  const openFiles = useMemo(
    () => openFileIds.map((id) => findFileById(localFiles, id)).filter(Boolean) as VnpuFile[],
    [localFiles, openFileIds]
  );
  
  const activeFile = useMemo(
    () => (activeFileId ? findFileById(localFiles, activeFileId) : undefined),
    [localFiles, activeFileId]
  );

  const handleFileSelect = (file: VnpuFile) => {
    if (file.type !== "folder") {
      if (!openFileIds.includes(file.id)) {
        setOpenFileIds([...openFileIds, file.id]);
      }
      setActiveFileId(file.id);
    }
  };

  const handleToggleFolder = (fileId: string) => {
    setLocalFiles((prev) => {
      const toggle = (items: VnpuFile[]): VnpuFile[] =>
        items.map((item) => {
          if (item.id === fileId) {
            return { ...item, isExpanded: !item.isExpanded };
          }
          if (item.children) {
            return { ...item, children: toggle(item.children) };
          }
          return item;
        });
      return toggle(prev);
    });
  };

  const handleTabSelect = (fileId: string) => {
    setActiveFileId(fileId);
  };

  const handleTabClose = (fileId: string) => {
    const newOpenIds = openFileIds.filter((id) => id !== fileId);
    setOpenFileIds(newOpenIds);
    if (activeFileId === fileId) {
      setActiveFileId(newOpenIds.length > 0 ? newOpenIds[newOpenIds.length - 1] : undefined);
    }
  };

  const handleCopyTensor = (tensor: Tensor) => {
    navigator.clipboard.writeText(JSON.stringify(tensor, null, 2));
  };

  const handleExportTensor = (tensor: Tensor) => {
    const blob = new Blob([JSON.stringify(tensor, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${tensor.name}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const isInitialLoading = filesLoading && localFiles.length === 0;

  return (
    <div className="flex flex-col h-screen bg-background" data-testid="ide-page">
      <header className="flex items-center justify-between gap-4 px-4 py-2 border-b bg-card">
        <div className="flex items-center gap-4">
          <h1 className="text-base font-semibold">vNPU IDE</h1>
          
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" size="sm" data-testid="dropdown-membrane">
                <span className="text-xs text-muted-foreground mr-1">Membrane:</span>
                <span className={
                  activeMembrane === "inner" ? "text-chart-1" :
                  activeMembrane === "trans" ? "text-chart-2" :
                  "text-chart-3"
                }>{activeMembrane}</span>
                <ChevronDown className="h-3 w-3 ml-1" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent>
              <DropdownMenuItem onClick={() => setActiveMembrane("inner")}>
                <span className="text-chart-1">inner</span>
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => setActiveMembrane("trans")}>
                <span className="text-chart-2">trans</span>
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => setActiveMembrane("outer")}>
                <span className="text-chart-3">outer</span>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>

          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" size="sm" data-testid="dropdown-device">
                <span className="text-xs text-muted-foreground mr-1">Device:</span>
                <span className="text-chart-5">{activeDeviceId || "none"}</span>
                <ChevronDown className="h-3 w-3 ml-1" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent>
              {devices.map((device) => (
                <DropdownMenuItem
                  key={device.id}
                  onClick={() => setActiveDeviceId(device.id)}
                >
                  <span className="text-chart-5">{device.name}</span>
                  <span className="text-muted-foreground ml-2 text-xs">({device.kind})</span>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>

        <div className="flex items-center gap-2 flex-1 max-w-md">
          <div className="relative flex-1">
            <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              placeholder="Search files..."
              className="pl-9 h-8"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              data-testid="input-search"
            />
          </div>
        </div>

        <div className="flex items-center gap-1">
          <Button variant="ghost" size="icon" data-testid="button-settings">
            <Settings className="h-4 w-4" />
          </Button>
          <ThemeToggle />
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        <aside className="w-60 border-r bg-sidebar flex flex-col">
          <div className="flex items-center justify-between px-3 py-2 border-b">
            <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
              Explorer
            </span>
            <Button variant="ghost" size="icon" className="h-6 w-6" data-testid="button-new-file">
              <Plus className="h-3 w-3" />
            </Button>
          </div>
          <ScrollArea className="flex-1">
            {isInitialLoading ? (
              <FileSkeleton />
            ) : (
              <FileTree
                files={localFiles}
                activeFileId={activeFileId}
                onFileSelect={handleFileSelect}
                onToggleFolder={handleToggleFolder}
              />
            )}
          </ScrollArea>
        </aside>

        <main className="flex-1 flex flex-col overflow-hidden">
          <TabBar
            openFiles={openFiles}
            activeFileId={activeFileId}
            onTabSelect={handleTabSelect}
            onTabClose={handleTabClose}
          />
          
          <div className="flex-1 overflow-hidden">
            {isInitialLoading ? (
              <div className="flex items-center justify-center h-full">
                <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
              </div>
            ) : activeFile ? (
              <CodeEditor
                content={activeFile.content || ""}
                fileName={activeFile.name}
                line={editorState.line}
                column={editorState.column}
                membrane={activeMembrane}
                device={activeDeviceId}
              />
            ) : (
              <div className="flex items-center justify-center h-full text-muted-foreground">
                <div className="text-center">
                  <p className="text-lg">No file open</p>
                  <p className="text-sm">Select a file from the explorer to start editing</p>
                </div>
              </div>
            )}
          </div>
        </main>

        <aside className="w-80 border-l bg-card flex flex-col">
          <Tabs value={rightPanelTab} onValueChange={setRightPanelTab} className="flex flex-col h-full">
            <TabsList className="w-full justify-start rounded-none border-b bg-transparent h-auto p-0">
              <TabsTrigger
                value="tensors"
                className="rounded-none border-b-2 border-transparent data-[state=active]:border-chart-1 data-[state=active]:bg-transparent px-4 py-2"
                data-testid="tab-tensors"
              >
                Tensors
              </TabsTrigger>
              <TabsTrigger
                value="graph"
                className="rounded-none border-b-2 border-transparent data-[state=active]:border-chart-2 data-[state=active]:bg-transparent px-4 py-2"
                data-testid="tab-graph"
              >
                Graph
              </TabsTrigger>
              <TabsTrigger
                value="devices"
                className="rounded-none border-b-2 border-transparent data-[state=active]:border-chart-3 data-[state=active]:bg-transparent px-4 py-2"
                data-testid="tab-devices"
              >
                Devices
              </TabsTrigger>
            </TabsList>
            
            <TabsContent value="tensors" className="flex-1 mt-0 overflow-hidden">
              {tensorsLoading ? (
                <PanelSkeleton />
              ) : (
                <TensorInspector
                  tensors={tensors}
                  onCopyTensor={handleCopyTensor}
                  onExportTensor={handleExportTensor}
                />
              )}
            </TabsContent>
            
            <TabsContent value="graph" className="flex-1 mt-0 overflow-hidden">
              {graphsLoading || kernelsLoading ? (
                <div className="flex items-center justify-center h-full">
                  <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
                </div>
              ) : (
                <GraphVisualizer
                  graph={activeGraph}
                  kernels={kernels}
                />
              )}
            </TabsContent>
            
            <TabsContent value="devices" className="flex-1 mt-0 overflow-hidden p-3">
              {devicesLoading ? (
                <PanelSkeleton />
              ) : (
                <DeviceMonitor
                  devices={devices}
                  activeDeviceId={activeDeviceId}
                  onDeviceSelect={setActiveDeviceId}
                />
              )}
            </TabsContent>
          </Tabs>
        </aside>
      </div>
    </div>
  );
}
