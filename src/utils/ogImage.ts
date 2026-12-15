import { fontData, experimental_getFontFileURL } from "astro:assets";
import satori from "satori";
import sharp from "sharp";
import { getFontPathByWeight } from "./getFontPathByWeight";

export const OG_WIDTH = 1200;
export const OG_HEIGHT = 630;

const palette = {
  background: "#fcfcfb",
  foreground: "#1b1c1e",
  muted: "#5d6470",
  border: "#e2e2dc",
  accent: "#006cac",
};

export type OgCard = {
  /** Small uppercase label, e.g. the site focus. */
  eyebrow: string;
  title: string;
  subtitle?: string;
  footerLeft: string;
  footerRight: string;
};

async function loadOgFonts(url: URL) {
  const sans = fontData["--font-ibm-plex-sans"];
  const mono = fontData["--font-google-sans-code"];
  const sansRegularPath = getFontPathByWeight(sans, 400);
  const sansSemiBoldPath = getFontPathByWeight(sans, 600);
  const monoPath =
    getFontPathByWeight(mono, 500) ?? getFontPathByWeight(mono, 400);

  if (!sansRegularPath || !sansSemiBoldPath || !monoPath) {
    throw new Error("Cannot find the font paths for OG image generation.");
  }

  const [regular, semibold, monoData] = await Promise.all(
    [sansRegularPath, sansSemiBoldPath, monoPath].map(path =>
      fetch(experimental_getFontFileURL(path, url)).then(res =>
        res.arrayBuffer()
      )
    )
  );

  return [
    {
      name: "IBM Plex Sans",
      data: regular,
      weight: 400 as const,
      style: "normal" as const,
    },
    {
      name: "IBM Plex Sans",
      data: semibold,
      weight: 600 as const,
      style: "normal" as const,
    },
    {
      name: "Google Sans Code",
      data: monoData,
      weight: 500 as const,
      style: "normal" as const,
    },
  ];
}

function titleSize(title: string): number {
  if (title.length <= 48) return 64;
  if (title.length <= 82) return 52;
  return 44;
}

function buildCard(card: OgCard) {
  const monogram = {
    type: "div",
    props: {
      style: {
        width: 52,
        height: 52,
        borderRadius: 10,
        background: palette.accent,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        color: "#ffffff",
        fontFamily: "IBM Plex Sans",
        fontWeight: 600,
        fontSize: 30,
        lineHeight: 1,
      },
      children: "M",
    },
  };

  const headerLeft = {
    type: "div",
    props: {
      style: { display: "flex", alignItems: "center" },
      children: [
        monogram,
        {
          type: "div",
          props: {
            style: {
              display: "flex",
              flexDirection: "column",
              marginLeft: 16,
            },
            children: [
              {
                type: "div",
                props: {
                  style: {
                    fontFamily: "IBM Plex Sans",
                    fontSize: 24,
                    fontWeight: 600,
                    lineHeight: 1.2,
                    color: palette.foreground,
                  },
                  children: "ming6ao",
                },
              },
              {
                type: "div",
                props: {
                  style: {
                    fontFamily: "Google Sans Code",
                    fontSize: 13,
                    color: palette.muted,
                    marginTop: 4,
                  },
                  children: card.footerRight,
                },
              },
            ],
          },
        },
      ],
    },
  };

  const eyebrow = {
    type: "div",
    props: {
      style: {
        fontFamily: "Google Sans Code",
        fontSize: 14,
        color: palette.accent,
        letterSpacing: 2,
        textTransform: "uppercase",
      },
      children: card.eyebrow,
    },
  };

  const mainChildren: Record<string, unknown>[] = [
    {
      type: "div",
      props: {
        style: {
          fontFamily: "IBM Plex Sans",
          fontSize: titleSize(card.title),
          fontWeight: 600,
          lineHeight: 1.18,
          letterSpacing: -0.5,
          maxHeight: 195,
          overflow: "hidden",
          color: palette.foreground,
        },
        children: card.title,
      },
    },
  ];

  if (card.subtitle) {
    mainChildren.push({
      type: "div",
      props: {
        style: {
          fontFamily: "IBM Plex Sans",
          fontSize: 24,
          lineHeight: 1.45,
          color: palette.muted,
          marginTop: 20,
          maxHeight: 104,
          overflow: "hidden",
        },
        children: card.subtitle,
      },
    });
  }

  return {
    type: "div",
    props: {
      style: {
        width: "100%",
        height: "100%",
        background: palette.background,
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        padding: "60px 72px",
        fontFamily: "IBM Plex Sans",
      },
      children: [
        {
          type: "div",
          props: {
            style: {
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
            },
            children: [headerLeft, eyebrow],
          },
        },
        {
          type: "div",
          props: {
            style: {
              display: "flex",
              flexDirection: "column",
              justifyContent: "center",
              flex: 1,
              marginTop: 24,
              marginBottom: 24,
            },
            children: mainChildren,
          },
        },
        {
          type: "div",
          props: {
            style: {
              borderTop: `1px solid ${palette.border}`,
              paddingTop: 22,
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              fontFamily: "Google Sans Code",
              fontSize: 16,
              color: palette.muted,
            },
            children: [
              {
                type: "span",
                props: { children: card.footerLeft },
              },
              {
                type: "span",
                props: { children: "Machine Learning Systems" },
              },
            ],
          },
        },
      ],
    },
  };
}

export async function renderOgImage(card: OgCard, url: URL): Promise<Buffer> {
  const fonts = await loadOgFonts(url);
  const svg = await satori(buildCard(card), {
    width: OG_WIDTH,
    height: OG_HEIGHT,
    embedFont: true,
    fonts,
  });
  return sharp(Buffer.from(svg)).png().toBuffer();
}
