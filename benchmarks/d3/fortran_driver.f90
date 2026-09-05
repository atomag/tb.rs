program d3_fortran_benchmark
   use iso_fortran_env, only : int64
   use mctc_env, only : wp
   use mctc_io, only : structure_type, new
   use dftd3, only : d3_model, d3_param, rational_damping_param, &
      & new_d3_model, new_rational_damping, realspace_cutoff, get_dispersion
   implicit none

   integer :: natoms, iterations, samples, warmups
   integer :: sample, iteration, atom, cartesian, row, column, index, argument_status
   integer(int64) :: started, finished, clock_rate
   integer, allocatable :: atomic_numbers(:)
   real(wp), allocatable :: xyz(:, :), gradient(:, :), sigma(:, :), sample_ns(:)
   real(wp) :: energy, sink, warmup_sink, gradient_checksum, sigma_checksum
   real(wp) :: key
   integer :: position
   logical :: dump
   character(len=32) :: argument, mode
   type(structure_type) :: molecule
   type(d3_model) :: model
   type(d3_param) :: input
   type(rational_damping_param) :: parameter
   type(realspace_cutoff) :: cutoff

   call get_command_argument(1, argument, status=argument_status)
   if (argument_status /= 0) error stop "missing natoms"
   read(argument, *) natoms
   call get_command_argument(2, mode, status=argument_status)
   if (argument_status /= 0) error stop "missing mode"
   mode = trim(adjustl(mode))
   if (mode /= "energy" .and. mode /= "gradient") error stop "invalid mode"
   call get_command_argument(3, argument, status=argument_status)
   if (argument_status /= 0) error stop "missing iterations"
   read(argument, *) iterations
   call get_command_argument(4, argument, status=argument_status)
   if (argument_status /= 0) error stop "missing samples"
   read(argument, *) samples
   call get_command_argument(5, argument, status=argument_status)
   if (argument_status /= 0) error stop "missing warmups"
   read(argument, *) warmups
   call get_command_argument(6, argument, status=argument_status)
   dump = argument_status == 0 .and. trim(adjustl(argument)) == "dump"
   if (natoms <= 0 .or. iterations <= 0 .or. samples <= 0) error stop "invalid benchmark dimensions"

   allocate(atomic_numbers(natoms), xyz(3, natoms), gradient(3, natoms), sigma(3, 3))
   allocate(sample_ns(samples))
   call build_structure(natoms, atomic_numbers, xyz)
   call new(molecule, atomic_numbers, xyz)
   call new_d3_model(model, molecule)
   input = d3_param(s6=1.0_wp, s8=0.7875_wp, s9=1.0_wp, &
      & a1=0.4289_wp, a2=4.4407_wp, alp=14.0_wp)
   call new_rational_damping(parameter, input)
   cutoff = realspace_cutoff(cn=25.0_wp, disp2=50.0_wp, disp3=25.0_wp)

   call evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
   gradient_checksum = 0.0_wp
   index = 0
   do atom = 1, natoms
      do cartesian = 1, 3
         index = index + 1
         gradient_checksum = gradient_checksum + real(index, wp) * gradient(cartesian, atom)
      end do
   end do
   sigma_checksum = 0.0_wp
   index = 0
   do row = 1, 3
      do column = 1, 3
         index = index + 1
         sigma_checksum = sigma_checksum + real(index, wp) * sigma(row, column)
      end do
   end do
   if (mode == "energy") then
      gradient_checksum = 0.0_wp
      sigma_checksum = 0.0_wp
   end if

   warmup_sink = 0.0_wp
   do iteration = 1, warmups
      call evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
      warmup_sink = warmup_sink + sink_value(mode, energy, gradient, sigma)
   end do
   if (warmup_sink == huge(warmup_sink)) error stop "unreachable warmup sink"

   call system_clock(count_rate=clock_rate)
   sink = 0.0_wp
   do sample = 1, samples
      call system_clock(started)
      do iteration = 1, iterations
         call evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
         sink = sink + sink_value(mode, energy, gradient, sigma)
      end do
      call system_clock(finished)
      sample_ns(sample) = real(finished - started, wp) * 1.0e9_wp &
         / real(clock_rate, wp) / real(iterations, wp)
   end do

   do sample = 2, samples
      key = sample_ns(sample)
      position = sample - 1
      do while (position >= 1)
         if (sample_ns(position) <= key) exit
         sample_ns(position + 1) = sample_ns(position)
         position = position - 1
      end do
      sample_ns(position + 1) = key
   end do

   write(*, '(a,",",a,",",i0,",",i0,",",i0,3(",",f0.6),4(",",es25.17))') &
      & "fortran", trim(mode), natoms, iterations, samples, &
      & sample_ns((samples + 1) / 2), sample_ns(1), sample_ns(samples), &
      & energy, gradient_checksum, sigma_checksum, sink

   if (dump) then
      call get_dispersion(molecule, model, parameter, cutoff, energy, gradient, sigma)
      index = 0
      do atom = 1, natoms
         do cartesian = 1, 3
            write(*, '(a,",",i0,",",es25.17)') "gradient", index, gradient(cartesian, atom)
            index = index + 1
         end do
      end do
      index = 0
      do row = 1, 3
         do column = 1, 3
            write(*, '(a,",",i0,",",es25.17)') "sigma", index, sigma(row, column)
            index = index + 1
         end do
      end do
   end if

contains

subroutine build_structure(natoms, atomic_numbers, xyz)
   integer, intent(in) :: natoms
   integer, intent(out) :: atomic_numbers(natoms)
   real(wp), intent(out) :: xyz(3, natoms)
   integer :: atom
   real(wp) :: grid_column, grid_row, grid_layer

   do atom = 1, natoms
      select case (mod(atom - 1, 4))
      case (0)
         atomic_numbers(atom) = 6
      case (1)
         atomic_numbers(atom) = 7
      case (2)
         atomic_numbers(atom) = 8
      case default
         atomic_numbers(atom) = 1
      end select
      grid_column = real(mod(atom - 1, 4), wp)
      grid_row = real(mod((atom - 1) / 4, 4), wp)
      grid_layer = real((atom - 1) / 16, wp)
      xyz(1, atom) = 3.2_wp * grid_column + 0.17_wp * grid_row + 0.07_wp * grid_layer &
         & + 0.031_wp * real(mod(atom - 1, 3), wp)
      xyz(2, atom) = 3.0_wp * grid_row + 0.11_wp * grid_column + 0.13_wp * grid_layer &
         & + 0.029_wp * real(mod(atom - 1, 5), wp)
      xyz(3, atom) = 3.4_wp * grid_layer + 0.19_wp * grid_column + 0.07_wp * grid_row &
         & + 0.023_wp * real(mod(atom - 1, 7), wp)
   end do
end subroutine build_structure

subroutine evaluate(mode, molecule, model, parameter, cutoff, energy, gradient, sigma)
   character(len=*), intent(in) :: mode
   type(structure_type), intent(in) :: molecule
   type(d3_model), intent(in) :: model
   type(rational_damping_param), intent(in) :: parameter
   type(realspace_cutoff), intent(in) :: cutoff
   real(wp), intent(out) :: energy
   real(wp), intent(out) :: gradient(:, :), sigma(:, :)

   if (mode == "energy") then
      call get_dispersion(molecule, model, parameter, cutoff, energy)
      gradient(:, :) = 0.0_wp
      sigma(:, :) = 0.0_wp
   else
      call get_dispersion(molecule, model, parameter, cutoff, energy, gradient, sigma)
   end if
end subroutine evaluate

pure function sink_value(mode, energy, gradient, sigma) result(value)
   character(len=*), intent(in) :: mode
   real(wp), intent(in) :: energy
   real(wp), intent(in) :: gradient(:, :), sigma(:, :)
   real(wp) :: value

   value = energy
   if (mode == "gradient") value = value + gradient(1, 1) + sigma(1, 1)
end function sink_value

end program d3_fortran_benchmark
