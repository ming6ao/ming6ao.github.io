/**
 * Internal resolved configuration used throughout the codebase.
 *
 * Prefer editing `astro-paper.config.ts` instead of this file. This module exists to
 * apply defaults and expose a fully-resolved config shape (`ResolvedAstroPaperConfig`).
 */
import userConfig from "@/astro-paper.config";
import type { ResolvedAstroPaperConfig } from "./types/config";
import { PUBLIC_GOOGLE_SITE_VERIFICATION } from "astro:env/client";

const DEFAULT_OG_IMAGE = "default-og.jpg";
const socials = userConfig.socials ?? [];
const githubProfile = socials.find(social => social.name === "github")?.url;

const config: ResolvedAstroPaperConfig = {
  site: {
    ...userConfig.site,
    headerTitle: userConfig.site.headerTitle ?? userConfig.site.title,
    profile: githubProfile,
    tagline: userConfig.site.tagline ?? "Machine Learning Systems",
    ogImage: userConfig.site.ogImage ?? DEFAULT_OG_IMAGE,
    lang: userConfig.site.lang ?? "en",
    timezone: userConfig.site.timezone ?? "UTC",
    dir: userConfig.site.dir ?? "ltr",
    googleVerification:
      userConfig.site.googleVerification || PUBLIC_GOOGLE_SITE_VERIFICATION,
  },
  posts: {
    perPage: userConfig.posts?.perPage ?? 4,
    scheduledPostMargin:
      userConfig.posts?.scheduledPostMargin ?? 15 * 60 * 1000,
  },
  features: {
    dynamicOgImage: userConfig.features?.dynamicOgImage ?? true,
    editPost: userConfig.features?.editPost ?? { enabled: false },
  },
  socials,
  shareLinks: userConfig.shareLinks ?? [],
};

export default config;
