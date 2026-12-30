/* The frame of the page: navigation at the side, the current page inside. */

import {
  GitCompareArrowsIcon, HistoryIcon, LayoutDashboardIcon, MoonIcon,
  NetworkIcon, PlayIcon, SunIcon, TriangleAlertIcon, TrophyIcon,
} from "lucide-react";
import { Link, Route, Routes, useLocation } from "react-router-dom";

import { Nothing } from "@/components/common";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Sidebar, SidebarContent, SidebarGroup, SidebarHeader, SidebarInset,
  SidebarMenu, SidebarMenuBadge, SidebarMenuButton, SidebarMenuItem,
  SidebarProvider, SidebarTrigger, useSidebar,
} from "@/components/ui/sidebar";
import { Spinner } from "@/components/ui/spinner";
import { ToastProvider } from "@/components/ui/toast";
import { isTraining } from "@/lib/api";
import { StoreProvider, useStore } from "@/lib/store";
import { ComparePage } from "@/pages/compare";
import { OverviewPage } from "@/pages/overview";
import { RankingPage } from "@/pages/ranking";
import { RunPage } from "@/pages/run";
import { RunsPage } from "@/pages/runs";
import { TrainPage } from "@/pages/train";

const PAGES = [
  { path: "/", label: "Overview", icon: LayoutDashboardIcon },
  { path: "/train", label: "Train", icon: PlayIcon },
  { path: "/runs", label: "History", icon: HistoryIcon },
  { path: "/compare", label: "Compare", icon: GitCompareArrowsIcon },
  { path: "/ranking", label: "Best models", icon: TrophyIcon },
];

/*
 * Show the links to the pages.
 *
 * Purpose: also shows how many runs are going, on every page.
 */
function Navigation() {
  const { runs } = useStore();
  const { pathname } = useLocation();
  const { setOpenMobile } = useSidebar();
  const active = runs.filter(isTraining).length;
  return (
    <Sidebar collapsible="icon">
      <SidebarHeader>
        <Link className="flex items-center gap-2.5 p-1.5 font-semibold"
          to="/">
          <span className="flex size-7 shrink-0 items-center justify-center
            rounded-lg bg-[#257de0] text-white">
            <NetworkIcon className="size-4" />
          </span>
          <span className="truncate group-data-[collapsible=icon]:hidden">
            Neural lab
          </span>
        </Link>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarMenu>
            {PAGES.map(({ path, label, icon: Icon }) => (
              <SidebarMenuItem key={path}>
                <SidebarMenuButton tooltip={label}
                  isActive={path === "/" ? pathname === "/"
                    : pathname.startsWith(path)}
                  render={<Link onClick={() => setOpenMobile(false)}
                    to={path} />}>
                  <Icon />
                  <span>{label}</span>
                </SidebarMenuButton>
                {path === "/runs" && active > 0 && (
                  <SidebarMenuBadge>{active}</SidebarMenuBadge>
                )}
              </SidebarMenuItem>
            ))}
          </SidebarMenu>
        </SidebarGroup>
      </SidebarContent>
    </Sidebar>
  );
}

/*
 * Show the bar at the top and the current page below it.
 *
 * Purpose: the part of the window beside the navigation.
 */
function Main() {
  const { dark, setDark, error } = useStore();
  return (
    <SidebarInset className="min-w-0">
      <header className="sticky top-0 z-30 flex h-14 items-center
        justify-between border-b bg-background/85 px-4 backdrop-blur">
        <SidebarTrigger />
        <Button size="icon" variant="ghost" onClick={() => setDark(!dark)}
          aria-label={dark ? "Use light colours" : "Use dark colours"}>
          {dark ? <SunIcon /> : <MoonIcon />}
        </Button>
      </header>
      <div className="mx-auto w-full max-w-7xl space-y-6 p-4 sm:p-6">
        {error && (
          <Alert variant="error">
            <TriangleAlertIcon />
            <AlertTitle>The page is not up to date</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        <Routes>
          <Route element={<OverviewPage />} path="/" />
          <Route element={<TrainPage />} path="/train" />
          <Route element={<RunsPage />} path="/runs" />
          <Route element={<RunPage />} path="/runs/:id" />
          <Route element={<ComparePage />} path="/compare" />
          <Route element={<RankingPage />} path="/ranking" />
          <Route path="*" element={<Nothing title="No such page"
            text="Choose a page at the side." />} />
        </Routes>
      </div>
    </SidebarInset>
  );
}

/*
 * The whole page.
 *
 * Purpose: loads the shared data, then shows navigation and pages.
 */
export default function App() {
  return (
    <ToastProvider>
      <StoreProvider fallback={(error) => (
        <div className="flex min-h-svh items-center justify-center">
          {error ? <Nothing text={error} title="No connection" />
            : <Spinner className="size-6" />}
        </div>
      )}>
        <SidebarProvider>
          <Navigation />
          <Main />
        </SidebarProvider>
      </StoreProvider>
    </ToastProvider>
  );
}
