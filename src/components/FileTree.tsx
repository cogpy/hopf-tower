import { ChevronDown, ChevronRight, File, Folder, FolderOpen, Code2, Binary, Package, Shield } from "lucide-react";
import { cn } from "@/lib/utils";
import type { VnpuFile, FileType } from "@shared/schema";

interface FileTreeProps {
  files: VnpuFile[];
  activeFileId?: string;
  onFileSelect: (file: VnpuFile) => void;
  onToggleFolder: (fileId: string) => void;
}

function getFileIcon(type: FileType) {
  switch (type) {
    case "folder":
      return Folder;
    case "emo":
      return Code2;
    case "eld":
      return File;
    case "elb":
      return Binary;
    case "emb":
      return Shield;
    case "elmo":
      return Package;
    default:
      return File;
  }
}

function getFileColor(type: FileType): string {
  switch (type) {
    case "emo":
      return "text-chart-1";
    case "eld":
      return "text-chart-2";
    case "elb":
      return "text-chart-3";
    case "emb":
      return "text-chart-4";
    case "elmo":
      return "text-chart-5";
    default:
      return "text-muted-foreground";
  }
}

interface FileItemProps {
  file: VnpuFile;
  depth: number;
  activeFileId?: string;
  onFileSelect: (file: VnpuFile) => void;
  onToggleFolder: (fileId: string) => void;
}

function FileItem({ file, depth, activeFileId, onFileSelect, onToggleFolder }: FileItemProps) {
  const isFolder = file.type === "folder";
  const isActive = file.id === activeFileId;
  const Icon = isFolder ? (file.isExpanded ? FolderOpen : Folder) : getFileIcon(file.type);
  const ChevronIcon = file.isExpanded ? ChevronDown : ChevronRight;

  return (
    <div>
      <div
        className={cn(
          "flex items-center gap-1 px-2 py-1 cursor-pointer rounded-sm text-sm font-mono hover-elevate active-elevate-2",
          isActive && "bg-accent",
          !isActive && "hover:bg-accent/50"
        )}
        style={{ paddingLeft: `${depth * 12 + 8}px` }}
        onClick={() => {
          if (isFolder) {
            onToggleFolder(file.id);
          } else {
            onFileSelect(file);
          }
        }}
        data-testid={`file-item-${file.id}`}
      >
        {isFolder && (
          <ChevronIcon className="h-3 w-3 text-muted-foreground flex-shrink-0" />
        )}
        {!isFolder && <span className="w-3" />}
        <Icon className={cn("h-4 w-4 flex-shrink-0", isFolder ? "text-muted-foreground" : getFileColor(file.type))} />
        <span className={cn("truncate", isActive && "font-medium")}>{file.name}</span>
      </div>
      {isFolder && file.isExpanded && file.children && (
        <div>
          {file.children.map((child) => (
            <FileItem
              key={child.id}
              file={child}
              depth={depth + 1}
              activeFileId={activeFileId}
              onFileSelect={onFileSelect}
              onToggleFolder={onToggleFolder}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export function FileTree({ files, activeFileId, onFileSelect, onToggleFolder }: FileTreeProps) {
  return (
    <div className="py-2" data-testid="file-tree">
      {files.map((file) => (
        <FileItem
          key={file.id}
          file={file}
          depth={0}
          activeFileId={activeFileId}
          onFileSelect={onFileSelect}
          onToggleFolder={onToggleFolder}
        />
      ))}
    </div>
  );
}
