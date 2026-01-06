import { useMemo } from "react";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { MembraneType } from "@shared/schema";

interface CodeEditorProps {
  content: string;
  fileName: string;
  line: number;
  column: number;
  membrane: MembraneType;
  device?: string;
  onContentChange?: (content: string) => void;
}

type TokenType = 
  | "keyword"
  | "type"
  | "operator"
  | "string"
  | "number"
  | "comment"
  | "identifier"
  | "punctuation"
  | "membrane"
  | "device";

interface Token {
  type: TokenType;
  value: string;
}

const KEYWORDS = new Set([
  "vnpu", "device", "tensor", "kernel", "graph", "isolate", "policy",
  "membrane", "entry", "ports", "allows", "denies", "when", "and", "or",
  "true", "false"
]);

const TYPES = new Set([
  "f16", "f32", "i8", "i16", "i32", "i64", "u8", "bf16",
  "Intent", "Evidence", "Tensor", "Bytes"
]);

const MEMBRANES = new Set(["inner", "trans", "outer"]);
const DEVICES = new Set(["cpu", "cuda", "metal", "vulkan", "wasm"]);

function tokenizeLine(line: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;

  while (i < line.length) {
    if (line.slice(i, i + 2) === "//") {
      tokens.push({ type: "comment", value: line.slice(i) });
      break;
    }

    if (line[i] === '"') {
      let j = i + 1;
      while (j < line.length && line[j] !== '"') {
        if (line[j] === '\\') j++;
        j++;
      }
      tokens.push({ type: "string", value: line.slice(i, j + 1) });
      i = j + 1;
      continue;
    }

    if (/\d/.test(line[i])) {
      let j = i;
      while (j < line.length && /[\d.]/.test(line[j])) j++;
      tokens.push({ type: "number", value: line.slice(i, j) });
      i = j;
      continue;
    }

    if (/[a-zA-Z_]/.test(line[i])) {
      let j = i;
      while (j < line.length && /[a-zA-Z0-9_]/.test(line[j])) j++;
      const word = line.slice(i, j);
      
      if (KEYWORDS.has(word)) {
        tokens.push({ type: "keyword", value: word });
      } else if (TYPES.has(word)) {
        tokens.push({ type: "type", value: word });
      } else if (MEMBRANES.has(word)) {
        tokens.push({ type: "membrane", value: word });
      } else if (DEVICES.has(word)) {
        tokens.push({ type: "device", value: word });
      } else {
        tokens.push({ type: "identifier", value: word });
      }
      i = j;
      continue;
    }

    if (/[+\-*/<>=!&|]/.test(line[i])) {
      let op = line[i];
      if (line[i + 1] && /[=<>]/.test(line[i + 1])) {
        op += line[++i];
      }
      tokens.push({ type: "operator", value: op });
      i++;
      continue;
    }

    if (/[{}[\]();:,@.]/.test(line[i])) {
      tokens.push({ type: "punctuation", value: line[i] });
      i++;
      continue;
    }

    if (/\s/.test(line[i])) {
      let j = i;
      while (j < line.length && /\s/.test(line[j])) j++;
      tokens.push({ type: "identifier", value: line.slice(i, j) });
      i = j;
      continue;
    }

    tokens.push({ type: "identifier", value: line[i] });
    i++;
  }

  return tokens;
}

function getTokenColor(type: TokenType): string {
  switch (type) {
    case "keyword":
      return "text-chart-1 font-medium";
    case "type":
      return "text-chart-2";
    case "membrane":
      return "text-chart-4 font-medium";
    case "device":
      return "text-chart-5";
    case "string":
      return "text-chart-3";
    case "number":
      return "text-chart-5";
    case "comment":
      return "text-muted-foreground italic";
    case "operator":
      return "text-foreground";
    case "punctuation":
      return "text-muted-foreground";
    default:
      return "text-foreground";
  }
}

export function CodeEditor({ content, fileName, line, column, membrane, device }: CodeEditorProps) {
  const lines = useMemo(() => content.split("\n"), [content]);

  const tokenizedLines = useMemo(() => {
    return lines.map((l) => tokenizeLine(l));
  }, [lines]);

  return (
    <div className="flex flex-col h-full bg-background" data-testid="code-editor">
      <div className="flex items-center gap-2 px-4 py-2 border-b bg-card text-xs text-muted-foreground">
        <span className="font-mono">{fileName}</span>
      </div>
      
      <ScrollArea className="flex-1">
        <div className="p-4 font-mono text-sm">
          {tokenizedLines.map((tokens, lineIndex) => (
            <div key={lineIndex} className="flex">
              <span className="w-12 text-right pr-4 text-muted-foreground select-none text-xs leading-6">
                {lineIndex + 1}
              </span>
              <div className="flex-1 leading-6">
                {tokens.length === 0 ? (
                  <span>&nbsp;</span>
                ) : (
                  tokens.map((token, tokenIndex) => (
                    <span key={tokenIndex} className={getTokenColor(token.type)}>
                      {token.value}
                    </span>
                  ))
                )}
              </div>
            </div>
          ))}
        </div>
      </ScrollArea>
      
      <div className="flex items-center justify-between px-4 py-1.5 border-t bg-card text-xs">
        <div className="flex items-center gap-4">
          <span className="text-muted-foreground">
            Ln {line}, Col {column}
          </span>
          <span className="text-muted-foreground">vNPU IR</span>
        </div>
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1">
            <span className="text-muted-foreground">Membrane:</span>
            <span className={
              membrane === "inner" ? "text-chart-1" :
              membrane === "trans" ? "text-chart-2" :
              "text-chart-3"
            }>{membrane}</span>
          </span>
          {device && (
            <span className="flex items-center gap-1">
              <span className="text-muted-foreground">Device:</span>
              <span className="text-chart-5">{device}</span>
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
