import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { indexDir } from "./store.ts";

export const storeDir = () => indexDir(getAgentDir());
