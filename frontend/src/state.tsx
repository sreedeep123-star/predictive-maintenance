import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, type DatasetStatus, type ModelName } from "./api";

interface AppState {
  subset: string;
  setSubset: (s: string) => void;
  model: ModelName | null; // null = champion
  setModel: (m: ModelName | null) => void;
  datasets: DatasetStatus[];
  refreshDatasets: () => Promise<void>;
  apiOnline: boolean | null;
}

const Ctx = createContext<AppState | null>(null);

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [subset, setSubsetRaw] = useState(() => localStorage.getItem("pm.subset") ?? "FD001");
  const [model, setModel] = useState<ModelName | null>(null);
  const [datasets, setDatasets] = useState<DatasetStatus[]>([]);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  const setSubset = (s: string) => {
    localStorage.setItem("pm.subset", s);
    setSubsetRaw(s);
  };

  const refreshDatasets = useCallback(async () => {
    try {
      setDatasets(await api.datasets());
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshDatasets();
  }, [refreshDatasets]);

  return (
    <Ctx.Provider value={{ subset, setSubset, model, setModel, datasets, refreshDatasets, apiOnline }}>
      {children}
    </Ctx.Provider>
  );
}

export function useAppState(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useAppState outside provider");
  return v;
}
