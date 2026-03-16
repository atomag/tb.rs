program dlarrc_driver
  implicit none
  character :: jobt
  integer :: n
  integer :: eigcnt, lcnt, rcnt, info
  integer :: i
  double precision :: vl, vu, pivmin
  double precision, allocatable :: d(:), e(:)

  read(*,*) jobt, n, vl, vu, pivmin
  allocate(d(n), e(n))
  read(*,*) (d(i), i=1,n)
  read(*,*) (e(i), i=1,n)

  call dlarrc(jobt, n, vl, vu, d, e, pivmin, eigcnt, lcnt, rcnt, info)
  write(*,'(4(I0,1X))') eigcnt, lcnt, rcnt, info
end program dlarrc_driver
