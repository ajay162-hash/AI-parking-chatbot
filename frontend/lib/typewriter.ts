export function simulateTypewriter(
  fullText: string,
  onChar: (accumulated: string) => void,
  speed: number = 12,
): Promise<void> {
  const text = fullText ?? "";

  return new Promise((resolve) => {
    if (!text.length) {
      onChar("");
      resolve();
      return;
    }

    let index = 0;
    let acc = "";

    const tick = () => {
      if (index >= text.length) {
        resolve();
        return;
      }

      acc += text[index];
      index += 1;
      onChar(acc);
      setTimeout(tick, speed);
    };

    tick();
  });
}
