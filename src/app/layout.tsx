import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VisionGuard | Industrial QA Station",
  description: "Enterprise generalized anomaly detection via PyTorch Backend",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="h-screen overflow-y-auto bg-[#09090b] text-zinc-100 p-8">
        <main className="max-w-6xl mx-auto w-full">
          {children}
        </main>
      </body>
    </html>
  );
}
