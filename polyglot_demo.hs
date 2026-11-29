-- Polyglot demo (Haskell): LCG random numbers -> attention, naive matmul, logistic regression
-- Run: runghc polyglot_demo.hs   (no timing printed; see LANGUAGE_STATUS.md)
import Data.Bits (shiftR)
import Data.List (foldl', transpose)
import Data.Word (Word64)
import Text.Printf (printf)

-- LCG state threaded through a State-like pair (value, next state)
nxt :: Word64 -> (Double, Word64)
nxt s = let s' = s * 6364136223846793005 + 1442695040888963407
        in (fromIntegral (s' `shiftR` 11) / 9007199254740992.0 - 0.5, s')

mat :: Int -> Int -> Word64 -> ([[Double]], Word64)
mat r c s0 = go r s0 []
  where
    go 0 s acc = (reverse acc, s)
    go k s acc = let (row, s') = rowOf c s [] in go (k - 1) s' (row : acc)
    rowOf 0 s acc = (reverse acc, s)
    rowOf k s acc = let (x, s') = nxt s in rowOf (k - 1) s' (x : acc)

dot :: [Double] -> [Double] -> Double
dot a b = foldl' (+) 0 (zipWith (*) a b)

softmax :: [Double] -> [Double]
softmax xs = let m = maximum xs; es = map (\x -> exp (x - m)) xs; z = sum es in map (/ z) es

main :: IO ()
main = do
  let (q, s1) = mat 64 32 42
      (k, s2) = mat 64 32 s1
      (v, s3) = mat 64 32 s2
      sc i = [dot (q !! i) (k !! j) / sqrt 32 | j <- [0 .. 63]]
      o i = foldl' (zipWith (+)) (replicate 32 0)
              [map (* p) (v !! j) | (j, p) <- zip [0 ..] (softmax (sc i))]
      oAll = map o [0 .. 63]
      total = sum (map sum oAll)
      r0 = head oAll
  printf "attention_sum=%.6f first=%.6f %.6f %.6f\n" total (r0 !! 0) (r0 !! 1) (r0 !! 2)

  let (a, s4) = mat 160 160 s3
      (b, s5) = mat 160 160 s4
      bt = transpose b
      c = [[dot row col | col <- bt] | row <- a]
      tr = sum [c !! i !! i | i <- [0 .. 159]]
  printf "matmul_trace=%.6f\n" tr  -- no timing: Haskell list version is not timed here

  let (x, s6) = mat 200 4 s5
      tw = [1.5, -2.0, 0.5, 1.0]
      (noise, _) = foldl' (\(acc, s) _ -> let (e, s') = nxt s in (acc ++ [e], s')) ([], s6) [1 .. 200 :: Int]
      y = [if dot row tw + 0.3 + 0.2 * e > 0 then 1 else 0 | (row, e) <- zip x noise] :: [Double]
      step (w, bias) _ =
        let ps = [1 / (1 + exp (negate (bias + dot row w))) | row <- x]
            gw = foldl' (zipWith (+)) (replicate 4 0) [map (* (p - yi)) row | (row, p, yi) <- zip3 x ps y]
            gb = sum [p - yi | (p, yi) <- zip ps y]
        in (zipWith (\wj g -> wj - 0.5 * g / 200) w gw, bias - 0.5 * gb / 200)
      (wF, bF) = foldl' step (replicate 4 0, 0) [0 .. 300 :: Int]
      ok = length [() | (row, yi) <- zip x y, ((bF + dot row wF) > 0) == (yi == 1)]
  printf "accuracy=%.4f\n" (fromIntegral ok / 200 :: Double)
